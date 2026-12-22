"""Breakdown estimate ('breakdown_integral' feature): the criterion on one field, shared with the AC and transient
currents of breakdown_time.py (LineCriterion, line_start_args, the Params, validation, estimates), and the
electrostatics feature: field lines of E traced from start points (core.field_lines; tensor windows, triangles,
tetrahedra) and the Townsend ionisation integral K = int (alpha - eta)^+ ds along each (built-in air, a custom Townsend
gas, or alpha / eta expressions of E and p), the streamer criterion K >= k_critical and, the field being linear in the
applied voltages, the scale of those voltages at inception (K of the scaled field, root per line, no re-solve). Scalars
<feature>_k_max / _inception_voltage / _margin (solver_hooks.ScalarFeature, merged by the Session), a table result per
line with the traced polylines; evaluated on read from the latest solution, kept while the field is unchanged."""
# Rules: Cartesian 2D (planar or axisymmetric (r, z): lines in the drawn plane) and 3D tetrahedra; refused on 1D models,
# polar / spherical grids, azimuthal orders m != 0 and a moving mesh. The field is copied to the host once per
# evaluation (gpu backend too); tensor lines stop in held cells (E = 0 there, left out of the interpolation),
# element-mesh lines stop at the weak field inside conductors, in the PML ring and in infinite-element layers. Lines
# run in the gas only: a cell / element of the last assembly with a relative permittivity (any diagonal component)
# above gas_permittivity_max is a solid or liquid, where they stop. The voltages are those of the traced field: a
# driven electrode counts with its waveform at that time.
import hashlib
import math
import numpy as np

from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.constants import EPS0, TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.field_lines import (AIR_TOWNSEND_A, AIR_TOWNSEND_B, MEEK_CRITICAL_K, STATUS_NAMES, GridSampler,
                                 IonizationPaths, TownsendIonization, trace_bytes, trace_field_lines)
from ...core.maxwell_stress import grid_surface
from ...core.memory_estimate import BOOL_BYTES, FLOAT64_BYTES, MemoryEstimate, window_cell_count
from ...core.model_check import model_check_of
from ...fem.field_samplers import LagrangeGradientSampler
from ...model.definition_helpers import azimuthal_order_of
from ...model.definition_infinite import INFINITE_ELEMENTS_FEATURE
from ...model.expressions import ExpressionError, compile_expression, is_identifier
from ...model.geometry import expand_entities
from ...model.schema import FeatureType, Issue, Param, feature_path, resolve_values

BREAKDOWN_FEATURE = 'breakdown_integral'
BREAKDOWN_SUFFIXES = ('k_max', 'inception_voltage', 'margin')
SEED_OFFSET = 1e-6          # x the window diagonal: start points moved this far off the body surface (into the field)
GAS_PERMITTIVITY_MAX = 1.1  # default gas_permittivity_max: above gases (SF6 at 10 bar ~1.02), below solids, liquids
_PERMITTIVITY_RTOL = 1e-6   # float32 coefficients: a permittivity equal to the limit still counts as gas
_ZERO_CROSSING = 1e-6       # a driven spread below this x the voltage amplitudes is a zero crossing (inception_scales
#                             searches factors up to 1e6)
_SEED_MODES = ('surface', 'segment')
_SEED_CHOICES = ('spread', 'strongest')
_GASES = ('air', 'townsend', 'expression')
_EXPRESSION_NAMES = ('E', 'p')   # the alpha / eta expression variables: |E| [V/m], pressure [Pa]
_AIR_ALPHA = f'{AIR_TOWNSEND_A:.4f} * p * exp(-{AIR_TOWNSEND_B:.2f} * p / E)'
# time recipe (guesses): accepted + rejected steps of a line, host bytes / Python calls per point and sampler call
_STEPS_GUESS = 120
_POINT_BYTES = {TENSOR_MESH: 600.0, TRIANGLE_MESH: 4000.0, TETRAHEDRON_MESH: 6000.0}
_SAMPLER_CALLS = {TENSOR_MESH: 60, TRIANGLE_MESH: 150, TETRAHEDRON_MESH: 150}
_ROOT_ITERATIONS = 52   # IonizationPaths.inception_scales: two bracket ends + 50 bisections
_SEGMENT_BYTES = 30 * FLOAT64_BYTES   # per segment and integral: scaled field, coefficients, means


# ---- gas models ----
class ExpressionIonization:
    """alpha and eta [1/m] as expressions of E (|E| [V/m]), p (pressure [Pa]) and the model parameters."""

    def __init__(self, alpha, eta, pressure, parameters):
        self.alpha = compile_expression(alpha)
        self.eta = compile_expression(eta)
        self.namespace = {**parameters, 'p': float(pressure)}

    def coefficients(self, field) -> tuple:
        namespace = {**self.namespace, 'E': field}
        return tuple(np.broadcast_to(np.asarray(expression.evaluate(namespace), dtype=np.float64), field.shape)
                     for expression in (self.alpha, self.eta))


def gas_model(values, parameters):
    """Ionisation model of the feature values: TownsendIonization (air: core.field_lines AIR_TOWNSEND_A / _B, or the
    given constants) or ExpressionIonization."""
    if values['gas'] == 'expression':
        return ExpressionIonization(values['alpha'], values['eta'], values['pressure'], parameters)
    a, b = ((AIR_TOWNSEND_A, AIR_TOWNSEND_B) if values['gas'] == 'air'
            else (values['townsend_a'], values['townsend_b']))
    return TownsendIonization(a, b, values['pressure'], values['attachment'])


# ---- runtime ----
class BreakdownReport:
    """One evaluation: the traced FieldLines, the path of each line (two half-lines per segment start point), and per
    path its start point (n, d), K [1] and inception scale [1] (the factor on every applied voltage and charge at which
    K reaches k_critical; inf: not within 1e6 x); reference_voltage [V]."""

    def __init__(self, lines, path_of_line, seeds, k, scales, reference_voltage):
        self.lines = lines
        self.path_of_line = path_of_line
        self.seeds = seeds
        self.k = k
        self.scales = scales
        self.reference_voltage = float(reference_voltage)
        self.k_max_path = int(np.argmax(k))
        self.inception_path = int(np.argmin(scales))

    @property
    def k_max(self) -> float:
        return float(self.k[self.k_max_path])

    @property
    def margin(self) -> float:
        return float(self.scales[self.inception_path])

    @property
    def inception_voltage(self) -> float:
        return self.margin * self.reference_voltage

    def path_lengths(self) -> np.ndarray:
        return np.bincount(self.path_of_line, weights=self.lines.length, minlength=len(self.k))

    def path_status(self) -> list:
        names = [[] for _ in self.k]
        for line, path in enumerate(self.path_of_line):
            names[path].append(STATUS_NAMES[int(self.lines.status[line])])
        return [' / '.join(entry) for entry in names]


class LineCriterion:
    """The criterion on one field, whatever solver it comes from: the start points (surface candidates with their
    outward normals, or the segment points), the gas model and the trace settings (arguments: line_start_args).
    start_points picks where the lines start, traced_report follows them through a FieldSampler. K depends on |E|
    along the lines only, and a surface start point is followed away from the body whatever the sign of E there: a
    field and its negative give the same report."""

    def __init__(self, name, grid_kind, domain, candidates, normals, values, model, length_scale, stop):
        self.name = name
        self.grid_kind = grid_kind
        self.domain = domain
        self.candidates = candidates   # (m, d) start point candidates
        self.normals = normals         # (m, d) outward unit normals (surface) or None (segment: traced both ways)
        self.values = dict(values)
        self.model = model
        self.length_scale = float(length_scale)
        self.stop = stop               # element meshes: host bool per element where lines end (beside solids), or None

    @property
    def label(self) -> str:
        return f"{BREAKDOWN_FEATURE} '{self.name}'"

    def _solids_text(self) -> str:
        """The materials without start points, for the error message."""
        return f"with eps_dc > gas_permittivity_max = {float(self.values['gas_permittivity_max']):g}"

    def start_points(self, magnitude, valid) -> tuple:
        """(indices of the candidates the lines start at, the weakest field followed [V/m]) from |E| (m,) and the
        validity (m,) at the candidates; ValueError when none lies in the gas in a nonzero field."""
        values = self.values
        usable = np.flatnonzero(valid & np.isfinite(magnitude) & (magnitude > 0.0))
        if not usable.size:
            where = 'on the surface of the selection' if self.normals is not None else 'on the start segment'
            raise ValueError(f'{self.label}: no start point {where} lies in the gas in a nonzero field (inside the '
                             f'window, outside held electrodes and outside materials {self._solids_text()}; on a '
                             'coated electrode select the coating)')
        floor = float(values['field_floor']) * float(magnitude[usable].max())
        if self.normals is None:
            return usable, floor
        return usable[_choose(self.candidates[usable], magnitude[usable], int(values['n_lines']),
                              values['seed_choice'])], floor

    def traced_report(self, sampler, chosen, field, floor, reference_voltage):
        """BreakdownReport of the lines from the candidates `chosen` through sampler; field (len(chosen), d): E there
        (its sign against the outward normal: a surface line leaves the body)."""
        values = self.values
        seeds = self.candidates[chosen]
        if self.normals is not None:
            outward = np.einsum('nd,nd->n', field, self.normals[chosen])
            directions = np.where(outward < 0.0, -1.0, 1.0)
            path_of_line = np.arange(len(seeds))
            traced = seeds
        else:
            traced = np.repeat(seeds, 2, axis=0)
            directions = np.tile([1.0, -1.0], len(seeds))
            path_of_line = np.repeat(np.arange(len(seeds)), 2)
        lines = trace_field_lines(sampler, traced, directions, length_scale=self.length_scale,
                                  max_steps=int(values['max_steps']), tolerance=float(values['tolerance']),
                                  max_field_change=float(values['max_field_change']), field_floor=floor)
        return self.line_report(lines, path_of_line, seeds, reference_voltage)

    def line_report(self, lines, path_of_line, seeds, reference_voltage):
        """BreakdownReport of traced FieldLines: K and the inception scale of every path."""
        paths = IonizationPaths(lines, path_of_line, len(seeds))
        k = paths.integrals(self.model)
        scales = paths.inception_scales(self.model, float(self.values['k_critical']))
        return BreakdownReport(lines, path_of_line, seeds, k, scales, reference_voltage)


class BreakdownIntegral(LineCriterion):
    """Runtime object of the electrostatics feature (solver_hooks.ScalarFeature): the report of the latest field is
    kept by a digest of the host field."""

    def __init__(self, *args):
        super().__init__(*args)
        self._digest = None
        self._report = None

    def _sampler(self, solver) -> tuple:
        """(FieldSampler of E on the host, stopped outside the gas; digest of the host field and that stop mask)."""
        if getattr(solver, 'mesh_displacement', None) is not None:
            raise ValueError(f'{self.label}: the physics lives on a moving mesh; field lines follow the reference mesh')
        digest = hashlib.blake2b(digest_size=16)
        limit = EPS0 * float(self.values['gas_permittivity_max']) * (1.0 + _PERMITTIVITY_RTOL)
        if self.grid_kind == TENSOR_MESH:
            window = solver.window
            components = [np.asarray(to_host(solver.fields.E_x[window]), dtype=np.float64),
                          np.asarray(to_host(solver.fields.E_y[window]), dtype=np.float64)]
            system = solver.system
            if system.assembled_c_xx is None:
                raise ValueError(f'{self.label}: needs a solve first')
            stop = np.asarray(to_host(system.fixed_user | (system.assembled_c_xx > limit)
                                      | (system.assembled_c_yy > limit)), dtype=bool)
            for array in (*components, stop):
                digest.update(np.ascontiguousarray(array).tobytes())
            centres = [self.domain.cell_centers()[axis][window[axis]] for axis in range(2)]
            edges = [self.domain.cell_edges()[axis][window[axis].start:window[axis].stop + 1] for axis in range(2)]
            return GridSampler(centres, edges, components, stop), digest.digest()
        dofs, coefficients = solver.nodal_field()
        tensor = solver.operator_tensor()
        if tensor is None:
            raise ValueError(f'{self.label}: needs a solve first')
        stop = self.stop | (np.einsum('mcc->mc', tensor) > limit).any(axis=1)
        for array in (coefficients, stop):
            digest.update(np.ascontiguousarray(array).tobytes())
        return LagrangeGradientSampler(self.domain, dofs, coefficients, -1.0, stop), digest.digest()

    def _reference_voltage(self, solver) -> float:
        """reference_voltage, or (0) the spread of the set voltages at the time of the traced field (solver.voltage:
        x the waveform of a driven region). ValueError without a spread; refused where driven voltages pass through 0
        (the inception scale of a vanished field has no voltage to multiply; model_check overridden: the spread of the
        declared amplitudes)."""
        given = float(self.values['reference_voltage'])
        if given > 0.0:
            return given
        # set voltages only: a floating / charge / current-driven region's voltage field is a 0 placeholder
        regions = [region for region in getattr(solver, 'held_regions', ())
                   if getattr(region, 'drive', 'voltage') == 'voltage']
        voltages = [float(solver.voltage(region)) for region in regions]
        spread = (max(voltages) - min(voltages)) if len(voltages) > 1 else (abs(voltages[0]) if voltages else 0.0)
        if any(getattr(region, 'waveform', None) is not None for region in regions):
            amplitude = max(abs(float(region.voltage)) for region in regions)
            if not spread > _ZERO_CROSSING * amplitude:
                model_check_of(self.domain).refuse(
                    f'{self.label}: the driven electrode voltages differ by {spread:.3g} V at the time of this field '
                    f'(amplitudes up to {amplitude:.3g} V): a waveform at a zero crossing has no inception voltage; '
                    'read the feature at a time when the voltage is applied (e.g. another duration)',
                    'the reference voltage is the spread of the declared amplitudes, but K and the margin are those '
                    'of the nearly vanished field, so the inception voltage (margin x reference) is not the physical '
                    'one', key=(self.label, 'zero crossing'))
                amplitudes = [float(region.voltage) for region in regions]
                spread = max(amplitudes) - min(amplitudes) if len(amplitudes) > 1 else amplitude
        if not spread > 0.0:
            raise ValueError(f'{self.label}: no voltage difference between the held electrodes ({voltages or "none"}); '
                             'set reference_voltage to the voltage the inception scale multiplies')
        return spread

    def report(self, solver) -> BreakdownReport:
        """The evaluation of the latest field (traced again only when the host field changed)."""
        sampler, digest = self._sampler(solver)
        if digest != self._digest:
            self._report = self._evaluate(sampler, solver)
            self._digest = digest
        return self._report

    def _evaluate(self, sampler, solver) -> BreakdownReport:
        reference_voltage = self._reference_voltage(solver)   # first: a zero crossing of the waveforms names itself
        field, valid = sampler(self.candidates)
        chosen, floor = self.start_points(np.sqrt(np.einsum('nd,nd->n', field, field)), valid)
        return self.traced_report(sampler, chosen, field[chosen], floor, reference_voltage)

    def feature_scalars(self, solver) -> dict:
        """{<feature>_k_max, _inception_voltage, _margin}; {} before the first solve."""
        if int(solver.state_revision) == 0:
            return {}
        report = self.report(solver)
        return {f'{self.name}_k_max': report.k_max, f'{self.name}_inception_voltage': report.inception_voltage,
                f'{self.name}_margin': report.margin}


def _choose(points, magnitude, count, choice) -> np.ndarray:
    """Indices of `count` start points: 'strongest' the largest |E| first; 'spread' farthest-point sampling from the
    strongest (each next point the farthest from those chosen; cost count x candidates)."""
    if count >= len(points):
        return np.arange(len(points))
    if choice == 'strongest':
        return np.argsort(-magnitude, kind='stable')[:count]
    chosen = [int(np.argmax(magnitude))]
    distance = np.linalg.norm(points - points[chosen[0]], axis=1)
    for _ in range(count - 1):
        following = int(np.argmax(distance))
        chosen.append(following)
        np.minimum(distance, np.linalg.norm(points - points[following], axis=1), out=distance)
    return np.array(chosen, dtype=np.int64)


def report_table(report, k_critical) -> dict:
    """Table of a BreakdownReport: one row per path (start point, K, inception scale and voltage, length, how its
    lines ended), plus k_max, margin, inception_voltage, the paths where K is largest / inception comes first
    (k_max_line, inception_line, 0-based rows) and the traced lines: points (m, d) [m], field_abs (m,) [V/m],
    line_start (n + 1,) node offsets, line_path (n,) row of each line."""
    dims = report.seeds.shape[1]
    axes = 'xyz'[:dims]
    lengths = report.path_lengths()
    status = report.path_status()
    rows = [[index, *(float(value) for value in report.seeds[index]), float(report.k[index]),
             float(report.scales[index]), float(report.scales[index] * report.reference_voltage),
             float(lengths[index]), status[index]] for index in range(len(report.k))]
    return {'kind': 'table',
            'columns': ['line', *(f'start_{axis}' for axis in axes), 'k', 'inception_scale', 'inception_voltage',
                        'length', 'end'],
            'units': ['', *('m' for _ in axes), '1', '1', 'V', 'm', ''],
            'rows': rows, 'k_max': report.k_max, 'k_max_line': report.k_max_path, 'margin': report.margin,
            'inception_voltage': report.inception_voltage, 'inception_line': report.inception_path,
            'k_critical': float(k_critical), 'reference_voltage': report.reference_voltage, **line_arrays(report)}


def line_arrays(report) -> dict:
    """The traced lines of a report as result arrays (report_table)."""
    lines = report.lines
    return {'points': lines.points, 'field_abs': lines.field, 'line_start': lines.start,
            'line_path': np.asarray(report.path_of_line, dtype=np.int64)}


def _breakdown_result(session, solver, runtime, feature_spec, options):
    """report_table of the latest field."""
    return report_table(runtime.report(solver), runtime.values['k_critical'])


# ---- apply ----
def _host_mask(mask) -> np.ndarray:
    return np.asarray(to_host(mask), dtype=bool)


def element_surface(mesh, body) -> tuple:
    """(points (m, d), outward normals (m, d), not normalised) of the edges / faces between the host bool per element
    `body` and the rest (or the mesh boundary) of a triangle / tetrahedron mesh. Points lie on the P2 geometry: the
    midside node of a curved edge, the (1/3, 1/3) point of a curved face (-1/9 corners + 4/9 edge midpoints), since a
    chord midpoint lies inside a convex curved body (in its field-free conductor)."""
    points = mesh.points
    dims = points.shape[1]
    body = np.asarray(body, dtype=bool)
    if dims == 2:
        pairs, owners, connectivity = mesh.edges, mesh.edge_elements, mesh.triangles
    else:
        pairs, owners, connectivity = mesh.faces, mesh.face_elements, mesh.tets
    first = owners[:, 0].astype(np.int64)
    second = owners[:, 1].astype(np.int64)
    interior = second >= 0
    in_first = body[first]
    chosen = np.flatnonzero(in_first != (interior & body[np.where(interior, second, 0)]))
    inner = np.where(in_first[chosen], first[chosen], second[chosen])
    nodes = pairs[chosen].astype(np.int64)
    corners = points[nodes]
    middle = corners.mean(axis=1)
    if dims == 2:
        normal = np.stack([corners[:, 1, 1] - corners[:, 0, 1], corners[:, 0, 0] - corners[:, 1, 0]], axis=1)
        surface = mesh.midside_points[chosen]
    else:
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        surface = middle
        if mesh.edge_midpoints is not None:
            count = np.int64(mesh.n_points)
            keys = mesh.edges[:, 0].astype(np.int64) * count + mesh.edges[:, 1].astype(np.int64)
            order = np.argsort(keys)
            midpoints = np.zeros_like(middle)
            for low, high in ((0, 1), (0, 2), (1, 2)):   # faces and edges list their nodes ascending
                edge = order[np.searchsorted(keys[order], nodes[:, low] * count + nodes[:, high])]
                midpoints += mesh.edge_midpoints[edge]
            surface = (4.0 * midpoints - corners.sum(axis=1)) / 9.0
    centroid = points[connectivity[inner]].mean(axis=1)
    normal[np.einsum('fd,fd->f', normal, middle - centroid) < 0.0] *= -1.0
    return surface, normal


def _owner(spec, feature_spec):
    for physics_spec in spec.physics:
        if any(feature is feature_spec for feature in physics_spec.features):
            return physics_spec
    raise ValueError(f"{BREAKDOWN_FEATURE} '{feature_spec.name}': no physics of the model holds it")


def _window_diagonal(domain) -> float:
    extent = domain.physical_extent()
    return float(math.sqrt(sum((extent[2 * axis + 1] - extent[2 * axis]) ** 2 for axis in range(len(extent) // 2))))


def line_start_args(ctx, solver, feature_spec, values, selection) -> tuple:
    """LineCriterion arguments: start point candidates (surface faces of the selected body, moved SEED_OFFSET x the
    window diagonal outward, or the segment points), the gas model and, on element meshes, the stop mask of the window
    edge and the infinite-element layers (the materials are added per evaluation)."""
    label = f"{BREAKDOWN_FEATURE} '{feature_spec.name}'"
    if int(getattr(solver, 'azimuthal_order', 0) or 0) != 0:
        raise ValueError(f'{label}: azimuthal_order != 0 (a cos(m phi) field has 3D field lines)')
    domain = ctx.domain
    grid_kind = domain.grid_kind
    coordinates = getattr(domain, 'coordinates', None)
    if coordinates is not None and (coordinates.grid != 'cartesian' or coordinates.line):
        raise ValueError(f"{label}: needs a Cartesian 2D or 3D domain, got coordinates '{coordinates.grid}'")
    if grid_kind == TENSOR_MESH and domain.dimensions != 2:
        raise ValueError(f'{label}: 3D tensor meshes are not supported (use tetrahedra)')
    dims = int(domain.dimensions)
    length_scale = _window_diagonal(domain)
    axisymmetric = bool(getattr(solver, 'axisymmetric', False))
    stop = None
    if grid_kind != TENSOR_MESH:
        stop = ~np.asarray(domain.window_elements(), dtype=bool)
        for feature in _owner(ctx.spec, feature_spec).features:
            if feature.enabled and feature.type == INFINITE_ELEMENTS_FEATURE:
                stop |= _host_mask(ctx.domain_mask(feature.selection))
    if values['seeds'] == 'surface':
        if not selection.entities:
            raise ValueError(f'{label}: seeds surface needs a selected body (the electrode the lines start on)')
        body = _host_mask(ctx.domain_mask(selection.entities))
        if not body.any():
            raise ValueError(f'{label}: the selection holds no {"cell" if grid_kind == TENSOR_MESH else "element"}')
        if grid_kind == TENSOR_MESH:
            surface = grid_surface(domain, body, axisymmetric)
            points, normals = surface.points.T, surface.area.T
        else:
            points, normals = element_surface(domain.mesh, body)
        size = np.linalg.norm(normals, axis=1)
        keep = size > 0.0   # axisymmetric tensor faces on the axis have no area
        normals = normals[keep] / size[keep, None]
        candidates = points[keep] + SEED_OFFSET * length_scale * normals
    else:
        start = np.array([values[f'start_{axis}'] for axis in 'xyz'[:dims]], dtype=np.float64)
        end = np.array([values[f'end_{axis}'] for axis in 'xyz'[:dims]], dtype=np.float64)
        fractions = (np.arange(int(values['n_lines'])) + 0.5) / int(values['n_lines'])
        candidates = start + fractions[:, None] * (end - start)
        normals = None
    return (feature_spec.name, grid_kind, domain, np.ascontiguousarray(candidates, dtype=np.float64), normals, values,
            gas_model(values, ctx.parameters), length_scale, stop)


def _apply(ctx, solver, feature_spec, values, selection):
    """BreakdownIntegral of an electrostatics solver."""
    if getattr(solver, 'kind', None) != 'electrostatics':
        raise ValueError(f"{BREAKDOWN_FEATURE} '{feature_spec.name}': needs electrostatics, got "
                         f'{type(solver).__name__}')
    return BreakdownIntegral(*line_start_args(ctx, solver, feature_spec, values, selection))


# ---- validation (CPU) ----
def validate_breakdown(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    spec = vctx.spec
    if spec.dimensions == 1:
        return [Issue('error', path, 'breakdown_integral needs a 2D or 3D model (field lines in the drawn plane or '
                                     'space)')]
    issues = []
    if spec.domain.coordinates != 'cartesian':
        issues.append(Issue('error', path, f"breakdown_integral needs Cartesian domain coordinates, got "
                                           f"'{spec.domain.coordinates}'"))
    settings = vctx.values(vctx.registry.physics_type(physics_spec.type).settings, physics_spec.settings)
    if azimuthal_order_of(settings) != 0:
        issues.append(Issue('error', path, 'breakdown_integral needs azimuthal_order 0 (field lines of a cos(m phi) '
                                           'field leave the drawn plane)'))
    if values is None:
        return issues
    if values['seeds'] == 'surface':
        try:
            entities = expand_entities(spec, feature_spec.selection)
        except (ValueError, KeyError, TypeError):   # reported by the selection checks
            entities = None
        if entities is not None and not entities:
            issues.append(Issue('error', path, "seeds 'surface' needs a selection: the electrode body the lines start "
                                               "on (or use seeds 'segment')"))
        elif entities and 'all' in entities:
            issues.append(Issue('error', path, "seeds 'surface' selects 'all', which has no surface inside the window: "
                                               'select the electrode objects'))
    else:
        issues.extend(_segment_issues(vctx, values, path))
    if values['gas'] == 'expression':
        names = set(vctx.parameters) | set(_EXPRESSION_NAMES)
        for name in ('alpha', 'eta'):
            try:
                compile_expression(values[name]).check_names(
                    names, 'an ionisation coefficient may use E (|E| in V/m), p (pressure in Pa) and parameters')
            except ExpressionError as exc:
                issues.append(Issue('error', path, f'{name}: {exc}'))
    return issues


def _segment_issues(vctx, values, path) -> list:
    """Segment ends inside the window (z only in 3D models)."""
    size = vctx.domain_size
    if size is None:
        return []
    sizes = (*size, vctx.size_z) if vctx.spec.dimensions == 3 else tuple(size)
    tolerance = 1e-9 * max(sizes)
    issues = []
    for end in ('start', 'end'):
        for axis, side in zip('xyz', sizes):
            value = values[f'{end}_{axis}']
            if not -tolerance <= value <= side + tolerance:
                issues.append(Issue('error', path, f'{end}_{axis} = {value:g} m lies outside the window (0 to '
                                                   f'{side:g} m)'))
    return issues


# ---- scalars, memory and time (CPU) ----
def breakdown_scalar_names(physics_spec, suffixes=BREAKDOWN_SUFFIXES) -> tuple:
    """<feature>_<suffix> per enabled breakdown_integral with an identifier name."""
    return tuple(f'{feature.name}_{suffix}' for feature in physics_spec.features
                 if feature.enabled and feature.type == BREAKDOWN_FEATURE and is_identifier(feature.name)
                 for suffix in suffixes)


def with_breakdown_scalars(scalar_outputs, suffixes=BREAKDOWN_SUFFIXES):
    """PhysicsType.scalar_outputs of scalar_outputs plus breakdown_scalar_names (a clash is listed twice: validation
    reports it)."""
    def outputs(settings_values, physics_spec):
        return tuple(scalar_outputs(settings_values, physics_spec)) + breakdown_scalar_names(physics_spec, suffixes)
    return outputs


BREAKDOWN_SCALARS_HELP = (
    ' Per enabled breakdown_integral: <feature>_k_max [1] (the largest ionisation integral over its field lines), '
    '<feature>_margin [1] (the factor on every applied voltage and charge at which the first line reaches '
    'k_critical: < 1 means streamer inception at the present voltages; inf when not within 1e6 x) and '
    '<feature>_inception_voltage [V] (margin x reference_voltage; driven voltages at the time of the field; no value '
    "at their zero crossing: an error, or with solver_defaults.model_check 'warning' the declared amplitudes with a "
    'warning). Example {"name": "V_inception", "expression": '
    '"electrostatics_gap_inception_voltage"}.')


def line_count(values) -> int:
    return int(values['n_lines']) * (2 if values['seeds'] == 'segment' else 1)


def breakdown_memory_estimate(values, n_selected_cells, mesh):
    """Host arrays of one evaluation: the traced nodes at max_steps (core.field_lines.trace_bytes), the start point
    candidates and, on tensor meshes, the float64 host copy of the window field and its held mask."""
    kind = getattr(mesh, 'kind', TENSOR_MESH)
    dims = 3 if kind == TETRAHEDRON_MESH else 2
    cells = max(int(n_selected_cells), 1)
    faces = 2 * dims * int(np.ceil(cells ** ((dims - 1) / dims)))
    items = [(f'{BREAKDOWN_FEATURE} field lines (host)', trace_bytes(line_count(values), values['max_steps'], dims)),
             (f'{BREAKDOWN_FEATURE} start points (host)', 4 * dims * FLOAT64_BYTES * faces)]
    if kind == TENSOR_MESH:
        items.append((f'{BREAKDOWN_FEATURE} host field copy', window_cell_count(mesh) * (dims * FLOAT64_BYTES
                                                                                         + BOOL_BYTES)))
    return MemoryEstimate.from_items(host_items=tuple(items))


def evaluation_time_item(name, values, mesh, count=1.0, per_step=False) -> te.TimeItem:
    """`count` evaluations (a guess: _STEPS_GUESS iterations of six sampler calls over the running lines, the root find
    over their segments)."""
    kind = getattr(mesh, 'kind', TENSOR_MESH)
    lines = line_count(values)
    iterations = min(_STEPS_GUESS, int(values['max_steps']))
    calls = 6 * iterations
    segments = lines * iterations
    ops = ((calls, te.PythonCalls(_SAMPLER_CALLS.get(kind, 150))),
           (calls, te.HostStream(lines * _POINT_BYTES.get(kind, 6000.0))),
           (_ROOT_ITERATIONS, te.HostStream(segments * _SEGMENT_BYTES)))
    return te.TimeItem(f"{BREAKDOWN_FEATURE} '{name}': field lines and ionisation integrals", 'evaluation', count,
                       count_kind='guess', ops=ops, per_step=per_step)


def _one_evaluation(name, values, mesh, context):
    return evaluation_time_item(name, values, mesh)


def with_breakdown_time(time_estimate, params=None, item=_one_evaluation):
    """PhysicsType.time_estimate of time_estimate plus item(name, values, mesh, context) per enabled
    breakdown_integral (default: one evaluation, on read, once per changed field); params: the feature's Params
    (default BREAKDOWN_PARAMS)."""
    def estimate(settings_values, mesh, context):
        base = time_estimate(settings_values, mesh, context)
        items = []
        for feature in context.physics_spec.features:
            if feature.enabled and feature.type == BREAKDOWN_FEATURE:
                try:
                    values = resolve_values(BREAKDOWN_PARAMS if params is None else params, feature.params,
                                            context.parameters)
                except ValueError:   # reported by validation
                    continue
                items.append(item(feature.name, values, mesh, context))
        return te.combine((base, te.TimeEstimate(items=tuple(items)))) if items else base
    return estimate


# ---- feature type ----
_SURFACE = (('seeds', ('surface',)),)
_SEGMENT = (('seeds', ('segment',)),)
_TOWNSEND_GASES = (('gas', ('air', 'townsend')),)


def _segment_params() -> tuple:
    params = []
    for end in ('start', 'end'):
        for axis in 'xyz':
            note = ' (3D models only; ignored in 2D)' if axis == 'z' else ''
            params.append(Param(f'{end}_{axis}', 'float', 0.0, label=f'Segment {end} {axis}', unit='m',
                                visible_if=_SEGMENT,
                                help=f'{axis} of the {end} of the segment the start points are spread along{note}.',
                                tip=f'Position along {axis} of the {end} of the line of start points.'))
    return tuple(params)


BREAKDOWN_PARAMS = (
    Param('seeds', 'choice', 'surface', choices=_SEED_MODES, label='Start points',
          choice_labels=(('surface', 'On the selected electrode'), ('segment', 'Along a line segment')),
          help="'surface': on the surface of the selected body (its faces toward the field, moved 1e-6 x the window "
               "diagonal off it), each line traced away from the body; 'segment': n_lines points evenly along the "
               'segment start -> end (cell midpoints), each line traced both ways (one path per point).',
          tip='Where the field lines start: on the surface of the selected electrode, or along a line you give.'),
    Param('n_lines', 'int', 32, min=1, max=100000, label='Number of field lines',
          help='Field lines (surface: chosen among the surface faces by seed_choice; all faces when fewer). Cost and '
               'memory scale with n_lines x max_steps.',
          tip='How many field lines are followed; more lines find the worst one more reliably but take longer.'),
    Param('seed_choice', 'choice', 'spread', choices=_SEED_CHOICES, label='Which surface points', visible_if=_SURFACE,
          choice_labels=(('spread', 'Spread over the surface'), ('strongest', 'Where the field is strongest')),
          help="'spread': farthest-point sampling over the surface starting at the strongest field (covers the "
               "electrode, always includes its field maximum); 'strongest': the faces of largest |E| (resolves the "
               'hot spot).',
          tip='Spread the start points over the whole electrode, or put them all where the field is strongest.'),
    *_segment_params(),
    Param('gas', 'choice', 'air', choices=_GASES, label='Gas',
          choice_labels=(('air', 'Air'), ('townsend', 'Townsend constants'), ('expression', 'Expressions')),
          help="Ionisation alpha and attachment eta [1/m]. 'air': alpha = A p exp(-B p / E) with Townsend's air "
               f'constants A = 15 1/(cm Torr) = {AIR_TOWNSEND_A:.4g} 1/(m Pa), B = 365 V/(cm Torr) = '
               f'{AIR_TOWNSEND_B:.4g} V/(m Pa) (Raizer, Gas Discharge Physics, table 4.1; fitted for E / p = 100 .. '
               '800 V/(cm Torr) = 75 .. 600 V/(m Pa): it underestimates alpha at lower E / p, e.g. near 3 MV/m at '
               "1 atm) and eta = attachment x p; 'townsend': the same form with townsend_a / townsend_b; "
               "'expression': alpha and eta as expressions of E (|E| in V/m), p (pressure in Pa) and parameters.",
          tip='The gas filling the gap: air, another gas given by its two Townsend constants, or your own formulas.'),
    Param('gas_permittivity_max', 'float', GAS_PERMITTIVITY_MAX, min=1.0, label='Largest permittivity of the gas',
          unit='1',
          help='Cells / elements with eps_dc (any diagonal component) above this are solids or liquids: field lines '
               'end on their surface and nothing is ionised inside, so behind a barrier or coating a gap needs start '
               'points of its own (the barrier as the selected body, or a segment). Start points inside them are '
               'skipped: for a coated electrode select the coating. Every other region counts as gas, also a drawn '
               'solid without eps_dc (1). Lower it for a foam below 1.1, raise it (e.g. 1e9) to follow lines '
               'through dielectrics.',
          tip='Materials with a larger relative permittivity than this are treated as solid insulators, which stop the '
              'discharge; all gases are close to 1.'),
    Param('pressure', 'float', 101325.0, min=0.0, min_exclusive=True, label='Gas pressure', unit='Pa',
          help='Gas pressure p (at the temperature the constants refer to, ~293 K); alpha / p and eta / p are '
               'functions of E / p.',
          tip='Pressure of the gas; 101325 Pa is one atmosphere.'),
    Param('townsend_a', 'float', AIR_TOWNSEND_A, min=0.0, min_exclusive=True, label='Townsend constant A',
          unit='1/(m Pa)', visible_if=(('gas', ('townsend',)),),
          help='A of alpha = A p exp(-B p / E) (1 1/(cm Torr) = 0.750 1/(m Pa)).',
          tip='First Townsend constant of the gas: the ionisation per length and pressure at very strong fields.'),
    Param('townsend_b', 'float', AIR_TOWNSEND_B, min=0.0, min_exclusive=True, label='Townsend constant B',
          unit='V/(m Pa)', visible_if=(('gas', ('townsend',)),),
          help='B of alpha = A p exp(-B p / E) (1 V/(cm Torr) = 0.750 V/(m Pa)).',
          tip='Second Townsend constant of the gas: sets how fast ionisation falls off at weaker fields.'),
    Param('attachment', 'float', 0.0, min=0.0, label='Attachment per pressure', unit='1/(m Pa)',
          visible_if=_TOWNSEND_GASES,
          help='eta / p: electron attachment eta = attachment x p [1/m], constant in E; 0 = none. Only the part of a '
               'line where alpha > eta counts.',
          tip='How strongly the gas captures free electrons (oxygen in air does); zero ignores it.'),
    Param('alpha', 'str', _AIR_ALPHA, label='Ionisation coefficient', visible_if=(('gas', ('expression',)),),
          help='alpha [1/m] as an expression of E [V/m], p [Pa] and parameters (finite and >= 0 for every E >= 0; '
               'E = 0 is evaluated too). Default: the air formula.',
          tip='Formula of the ionisation per length; it may use the field strength E and the pressure p.'),
    Param('eta', 'str', '0', label='Attachment coefficient', visible_if=(('gas', ('expression',)),),
          help='eta [1/m] as an expression of E [V/m], p [Pa] and parameters (finite and >= 0).',
          tip='Formula of the electron capture per length; it may use E and p.'),
    Param('k_critical', 'float', MEEK_CRITICAL_K, min=0.0, min_exclusive=True, label='Critical ionisation integral',
          unit='1',
          help='Streamer criterion K >= k_critical. Default ln(1e8) = 18.42 (Raether-Meek: an avalanche of ~1e8 '
               'electrons turns into a streamer); engineering practice uses ~9.15 for air in weakly non-uniform '
               'gaps, ~10.5 for SF6; Townsend breakdown of a uniform gap ln(1 + 1 / gamma) (~4.6 for gamma = 0.01).',
          tip='How large the ionisation integral must grow before a discharge starts; the default is the usual '
              'streamer criterion.'),
    Param('reference_voltage', 'float', 0.0, min=0.0, label='Reference voltage', unit='V',
          help='Voltage the inception scale multiplies (inception_voltage = margin x reference_voltage); 0 = the '
               'spread max - min of the held voltages of the physics (one held region: its |voltage|). A voltage '
               'with a waveform counts with its value at the time of the evaluated field, so the inception voltage is '
               'an instantaneous one; an error where the driven voltages pass through zero. A value given here is '
               'that of the same instant, not the amplitude.',
          tip='Voltage whose value at discharge onset is reported; zero uses the largest voltage difference '
              'between the electrodes.'),
    Param('max_steps', 'int', 2000, min=10, max=10 ** 7, label='Steps per line at most',
          help='Accepted steps per line at most (a line ends there: status max_steps).',
          tip='Upper limit of steps along one field line.'),
    Param('tolerance', 'float', 1e-5, min=0.0, max=0.1, min_exclusive=True, label='Path tolerance', unit='1',
          help='Position error per step / window diagonal (Dormand-Prince embedded estimate).',
          tip='How exactly each line follows the field; smaller is more exact and slower.'),
    Param('max_field_change', 'float', 0.05, min=0.0, max=1.0, min_exclusive=True, label='Field change per step',
          unit='1',
          help='Largest relative change of |E| over one step: resolves the ionisation integral, whose coefficients '
               'vary exponentially with E (each segment integrated exactly for an exponential).',
          tip='How much the field strength may change within one step; smaller gives a more exact integral.'),
    Param('field_floor', 'float', 1e-3, min=0.0, max=1.0, label='Weakest field followed', unit='1',
          help='Lines end where |E| falls below field_floor x the largest |E| at the start points (inside '
               'conductors on element meshes, beyond field nulls).',
          tip='Lines stop where the field is weaker than this fraction of the strongest starting field.'),
)

_DESCRIPTION = (
    'Streamer inception estimate along field lines of E. Lines start on the surface of the selected electrode (traced '
    'away from it) or along a segment (traced both ways), are followed by an adaptive Dormand-Prince 5(4) '
    'integration in arc length (all lines at once, host numpy; the field is copied to the host once per evaluation), '
    'and end at the window edge, a held electrode (tensor meshes: held cells, left out of the interpolation of the '
    'cell-centre E), a solid or liquid dielectric (eps_dc > gas_permittivity_max: ionisation is counted in the gas '
    'only, an avalanche ends on the surface), a weak field (inside conductors on element meshes: the finite-element '
    'gradient), the PML ring or an infinite-element layer. Along each line K = int (alpha(E) - eta(E))^+ ds, the '
    'ionisation integral over the part where alpha > eta. Electrostatics is linear, so K of every voltage and charge '
    'scaled by s is K of the scaled field: margin = the smallest s with K = k_critical over the lines (no re-solve), '
    'inception_voltage = margin x reference_voltage, the voltages those of the evaluated time (with an electrolyte '
    'the response is not linear: then an estimate). Cartesian 2D '
    '(planar or axisymmetric (r, z)) and 3D tetrahedra. Result: a table per line (k_max_line, inception_line) with '
    'the traced polylines; scalars <feature>_k_max / _inception_voltage / _margin (scalar outputs); evaluated on read '
    'from the latest solution.')

BREAKDOWN_FEATURE_TYPE = FeatureType(
    BREAKDOWN_FEATURE, 'Breakdown (ionisation integral)', 'monitor', 'domain', params=BREAKDOWN_PARAMS,
    min_entities=0, result_kind='table',
    summary='Estimates where and at which voltage the gas around an electrode starts to discharge, by following '
            'electric field lines and adding up the gas ionisation along them.',
    description=_DESCRIPTION, apply=_apply, result=_breakdown_result, validate=validate_breakdown,
    memory_estimate=breakdown_memory_estimate, grids=(TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH))
