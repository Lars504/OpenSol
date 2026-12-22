"""Model-layer definition of the 'electrostatics_bem' physics type (capacitance extraction of conductors in an
unbounded homogeneous dielectric by boundary elements on the conductor surfaces of a triangle (planar or axisymmetric
(r, z) 2D) or tetrahedron (3D) mesh: settings, conductor / capacitance matrix / probe features, validation, estimates)
and its selftest loader; registered by physics/potential/definition.register."""
import math

from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.circuit_export import REFERENCE_PIN
from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT32_BYTES, FLOAT64_BYTES, MemoryEstimate
from ...core.mirror import mirror_faces
from ...core.model_check import model_check_of
from ...fem.bem_hmatrix import (ACA_BATCH_VALUES, CG_MAX_ITERATIONS, CG_TOLERANCE_FACTOR, ETA, LEAF_SIZE,
                                 aca_rank_model, near_leaf_count, values_per_panel)
from ...fem.bem_laplace import CHUNK_VALUES, FAR_FACTOR, NEAR_FACTOR, RING_RULE_POINTS, RULE_POINTS, TOUCH_FACTOR
from ...model.definition_helpers import (AXISYMMETRIC_SPACE_SETTINGS, EXPORT_CLASH_NOTE, apply_matrix_marker,
                                         axisymmetric_issues, geometry_param, is_axisymmetric, numpy_calls,
                                         validate_points_inside)
from ...model.expressions import is_identifier
from ...model.schema import STATIONARY_STUDY, FeatureType, Issue, Param, PhysicsType, feature_path
from ...solvers.sparse_direct import scipy_available
from .definition_matrices import matrix_tables, node_subckt_export, subckt_pin_issues
from .definition_terminals import MATRIX_CONVENTIONS
from .solver_bem import (ACA_TOLERANCE, AUTO_DENSE_PANELS, DRIVES, FAST_FIELD_PAIRS, FIELD_INFOS, MAX_PANELS,
                         MAX_REFINEMENT, METHODS, fast_field, resolve_method, state_names)
from .terminal_network import mutual_from_maxwell

TYPE_NAME = 'electrostatics_bem'   # = selftests_bem.TYPE_NAME (selftests never import this)
INSTANCE_NAME = 'electrostatics_bem'
CONDUCTOR_FEATURE = 'conductor'
MATRIX_FEATURE = 'capacitance_matrix'
PROBE_FEATURE = 'potential_probe'
_GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
_PANEL_LIMIT = 2_000_000
# recipe (uncalibrated): float64 arrays a dense block streams per (target, panel) pair (centroid distances, ratio,
# kernel, the lower-triangle test and listing); listed pairs per panel within TOUCH / NEAR / FAR_FACTOR diameters on a
# smooth surface (3D: ~ pi rho^2 / 0.43 panels of area 0.43 d^2 within rho d; 2D: 2 rho along a curve), half of them
# in the lower triangle; float64 temporaries per analytic panel integral (3D: ~60 of 3 components; 2D ~20) and per
# product-rule point pair; a Cholesky factorisation n^3 / 3 flops, its solve 2 n^2 flops per conductor column; per
# field point and panel the far sums stream ~10 float64 arrays
_BLOCK_ARRAYS = 10
_ANALYTIC_BYTES = {3: 60 * 3 * FLOAT64_BYTES, 2: 20 * 2 * FLOAT64_BYTES}
_PRODUCT_BYTES = 8 * FLOAT64_BYTES
_FIELD_ARRAYS = 10
_FACE_AREA = math.sqrt(3.0) / 4.0   # x h^2: an equilateral face of edge h
# H-matrix recipe (uncalibrated; values per panel: fem.bem_hmatrix.values_per_panel): an ACA step streams the entry
# generator's ~_BLOCK_ARRAYS arrays per generated value plus the gathers / reductions of the k earlier factors (3 k
# values) and ~_ACA_STEP_CALLS numpy calls per lockstep step (a batch steps up to 2 x the model rank: its largest);
# a CG iteration multiplies every stored value twice for the far factors (W^T x, W t) and once for the near / diagonal
# blocks, applies the padded block-Jacobi inverses and loops over clusters (2 x 2 n / LEAF_SIZE products) and leaves.
# CG iterations a priori: the single layer has a condition ~ (diameter / panel size), block-Jacobi on leaves of
# LEAF_SIZE panels removes the leaf scale: kappa ~ (n / LEAF_SIZE)^(1 / (d - 1)), iterations 0.5 sqrt(kappa)
# ln(2 / tolerance).
_ACA_STEP_CALLS = 80
_CG_CALLS_PER_CLUSTER = 3
# Recompression (fem.bem_hmatrix._recompressed): QR of U and V and the products U T, V T' ~ 4 k flops per ACA factor
# value. Fast field sums (solver_bem.fast_field; fem.bem_hmatrix.point_sums_hmatrix, uncalibrated): near pairs at most
# near_leaf_count leaves of LEAF_SIZE panels per point; far blocks per cluster and tree level near_leaf_count on both
# trees (points: log2(points / LEAF_SIZE) levels, panels: log2(panels / LEAF_SIZE)), each costing the model rank x
# (d + 1 stacked rows per point + 1 per panel) factor values and rank x (points + panels) pair evaluations (a pivot
# column evaluates each pair once for all its rows); ~_NEAR_CHUNK_CALLS numpy calls per near chunk.
_RECOMPRESS_FLOPS = 4.0
_NEAR_CHUNK_CALLS = 30
# Axisymmetric ring panels (fem.bem_laplace module header): every kernel value is a complete elliptic integral (scipy
# ellipkm1; the field also ellipe), priced as _ELLIPTIC_PER_BESSEL of a te.BesselFunctions argument (the 'bessel' curve
# evaluates the four cephes functions J0, J1, Y0, Y1 per argument; K and E are cephes polynomial / logarithm forms of
# similar cost each; uncalibrated): the far entries (dense: the lower triangle, aca: the generated values), the listed
# pairs per tier (RING_RULE_POINTS: outer points x the 'ring' inner rule), the field sums (two per point and panel);
# an inner ring integral streams ~_RING_ARRAYS float64 arrays per inner point.
_ELLIPTIC_PER_BESSEL = 0.25
_RING_ARRAYS = 20


def _listed_per_panel(dimensions) -> dict:
    """Listed pairs per panel (lower triangle) by tier on a smooth surface / curve (recipe above)."""
    if dimensions == 3:
        within = {factor: math.pi * factor ** 2 / _FACE_AREA for factor in (TOUCH_FACTOR, NEAR_FACTOR, FAR_FACTOR)}
    else:
        within = {factor: 2.0 * factor for factor in (TOUCH_FACTOR, NEAR_FACTOR, FAR_FACTOR)}
    return {'touch': 0.5 * within[TOUCH_FACTOR], 'near': 0.5 * (within[NEAR_FACTOR] - within[TOUCH_FACTOR]),
            'middle': 0.5 * (within[FAR_FACTOR] - within[NEAR_FACTOR])}


_SETTINGS = (
    geometry_param(
        'conductors are infinitely long cylinders of the drawn cross-sections: capacitances per metre of depth (F/m), '
        'charges C/m; without a ground plane the total charge is held at 0 (only capacitances between conductors)',
        'the drawing is the meridional half-plane (x = r >= 0, y = z) of conductors of revolution about the x_lo edge: '
        'every conductor edge but those on the axis is a ring panel (the 3D single layer averaged over the ring: '
        'complete elliptic integrals K, E), so values are those of the whole bodies as in 3D (capacitances F, charges '
        'C, potentials relative to infinity or the ground plane z = ground_position; a single conductor has a '
        'capacitance); a model mirror plane stays refused',
        'capacitances and charges are per metre of depth.',
        'Capacitances and charges are those of the whole round bodies.',
        axis_text='a conductor drawn against it continues across it: no panel there',
        axis_tip='A conductor that reaches the axis is drawn against the left edge; that edge is not part of its '
                 'surface.'),
    Param('eps_r', 'float', 1.0, label='Relative permittivity', unit='1', min=0.0, min_exclusive=True,
          help='Relative permittivity of the one homogeneous dielectric filling all space around the conductors '
               '(vacuum / air 1). The model materials are not read: several dielectrics need the FEM electrostatics '
               'type (a FEM-BEM coupling is not built).',
          tip='Permittivity of the medium around the conductors, relative to vacuum.'),
    Param('panel_refinement', 'int', 0, label='Panel refinement', min=0, max=MAX_REFINEMENT,
          help='3D: each mesh face of a conductor surface is split into 4^level flat panels on the (curved, '
               'geometry_order 2) face; planar 2D: each mesh edge into 2^level chords of the curved edge. The surface '
               'resolution independent of the element size, one constant charge density per panel (capacitance error '
               '~ panel size^2 on curved surfaces). Panels grow 4x (2D 2x) per level, the dense matrix 16x (4x), the '
               'factorisation 64x (8x).',
          tip='Splits each surface triangle (3D) or edge (2D) of the conductors into smaller panels.'),
    Param('ground_plane', 'bool', False, label='Ground plane',
          help='An infinite grounded conducting plane z = ground_position (3D and axisymmetric (r, z): the plane '
               'normal to the axis at y = z = ground_position; planar 2D: the line y = ground_position) by image '
               'panels of sign -1: every conductor must lie strictly above it (a panel at '
               'or below it raises: touching is a short). Potentials are then relative to the plane; in planar 2D the '
               'net charge is free, so a single wire over ground has a capacitance.',
          tip='Adds an infinite grounded metal plane under the conductors.'),
    Param('ground_position', 'float', 0.0, label='Ground plane position', unit='m',
          visible_if=(('ground_plane', (True,)),),
          help='z (3D) or y (2D; axisymmetric: z = y) of the ground plane [m]; the conductors lie above it.',
          tip='Height of the ground plane.'),
    Param('field_output', 'bool', True, label='Field on the mesh',
          help='Evaluate V and E at every dielectric element centroid for display (elements x panels kernel sums, '
               'analytic near panels); off: the conductors, charge density, probes and matrices only (V shows the '
               'conductor potentials, E 0).',
          tip='Compute the potential and field map on the mesh elements.'),
    Param('method', 'choice', 'auto', label='Matrix method', choices=METHODS,
          choice_labels=(('auto', 'Automatic'), ('dense', 'Dense (exact)'), ('aca', 'Compressed (large models)')),
          help=f'dense: the full single-layer matrix (8 n^2 bytes) and its Cholesky factorisation (n^3 / 3 flops), '
               'exact to the quadrature. aca: a hierarchical matrix (fem.bem_hmatrix): clusters of at most '
               f'{LEAF_SIZE} panels, far cluster pairs (min diameter <= {ETA:g} x distance) by adaptive cross '
               'approximation to aca_tolerance, near pairs exact; memory and assembly ~ n log n, solved by '
               'conjugate gradients with a block-Jacobi preconditioner for all conductors at once (a run fails if '
               f'they do not converge). auto: dense up to {AUTO_DENSE_PANELS:,} panels, aca beyond. Host numpy on '
               'every backend. The field on the mesh and the probes (field_output): dense a direct sum over the '
               'panels; aca the same cluster trees (points against panels: near pairs exact, far pairs by ACA to '
               f'aca_tolerance) beyond {FAST_FIELD_PAIRS:,} points x panels.',
          tip='How the surface-charge equations are stored and solved:\n\n- Automatic: exact for small models, '
              'compressed for large ones.\n- Dense: exact, but memory grows with the square of the panel count.\n- '
              'Compressed: approximates the interaction of distant panel groups, for large models.'),
    Param('aca_tolerance', 'float', ACA_TOLERANCE, label='Compression tolerance', unit='1', min=1e-10, max=0.1,
          visible_if=(('method', ('auto', 'aca')),),
          help='Relative accuracy of each compressed far block (Frobenius norm) of method aca; the conjugate '
               f'gradients stop at {CG_TOLERANCE_FACTOR:g} x it (relative residual). Capacitances follow it to about '
               'the same relative level; ranks (memory) grow ~ log(1 / tolerance)^(d - 1).',
          tip='Accuracy of the compressed matrix: smaller is more accurate but uses more memory and time.'),
    Param('max_panels', 'int', 0, label='Panel limit', min=0, max=_PANEL_LIMIT,
          help=f"Refuse a model with more panels; 0 = the method's own limit (dense {MAX_PANELS['dense']:,}: matrix "
               "8 n^2 bytes, 3.2 GB, Cholesky minutes; aca "
               f"{MAX_PANELS['aca']:,}). Raise it knowingly; the solver also refuses a matrix larger than the free "
               'host memory (aca: its estimate).',
          tip='Largest number of surface panels the solve accepts (0: automatic).'),
)

_DRIVE_LABELS = (('voltage', 'Voltage'), ('floating', 'Floating (uncharged)'), ('charge', 'Given charge'))
_CONDUCTOR_PARAMS = (
    Param('drive', 'choice', 'voltage', label='Drive', choices=DRIVES, choice_labels=_DRIVE_LABELS,
          help="voltage: the conductor is held at 'voltage'. floating: an isolated conductor with net charge 0. "
               "charge: a conductor carrying the total charge 'charge'. floating / charge: the potential is solved "
               '(3D and axisymmetric: relative to infinity, or to the ground plane). Planar 2D without a ground '
               'plane needs a voltage-driven conductor (the total charge is held at 0, the potential at infinity is '
               'free).',
          tip='How the conductor is driven:\n\n- Voltage: held at the voltage you give.\n- Floating: an uncharged '
              'conductor; its voltage is found by the solve.\n- Charge: a conductor carrying the charge you give; '
              'its voltage is found by the solve.'),
    Param('voltage', 'float', 1.0, label='Voltage', unit='V', visible_if=(('drive', ('voltage',)),),
          help='Potential of the conductor (drive voltage) relative to infinity (3D, axisymmetric), the ground '
               'plane, or in planar 2D without one the common level of the voltage-driven conductors.',
          tip='Voltage of the conductor.'),
    Param('charge', 'float', 1e-12, label='Charge', unit='C/m', space_units=(('3d', 'C'), ('axisymmetric', 'C')),
          visible_if=(('drive', ('charge',)),),
          help='Total free charge on the conductor (drive charge): 3D and axisymmetric the whole conductor [C], '
               'planar 2D per metre of depth [C/m].',
          tip='Total charge of the conductor (planar models: per metre of depth).'),
)
_MATRIX_PARAMS = (
    Param('convention', 'choice', 'maxwell', label='Convention', choices=MATRIX_CONVENTIONS,
          choice_labels=(('maxwell', 'Maxwell (short-circuit)'), ('mutual', 'Mutual (circuit elements)')),
          help='Which matrix leads the table (both are in the result): maxwell = q = C v (charge of each conductor '
               'per volt of each conductor, the others at 0 V: C_ii > 0, C_ij <= 0); mutual = the capacitor network: '
               'diagonal = capacitance of conductor i to the reference (infinity / the ground plane; the row sum), '
               'off-diagonal = the capacitor between i and j (-C_ij).',
          tip='How the capacitance table is written:\n\n- Maxwell: the charge each conductor takes when one '
              'conductor is at 1 volt and all others at 0.\n- Mutual: the values of the capacitors between conductors '
              'and to the reference.\n\nBoth are in the result.'),)


# ---- apply (worker thread) ----
def _apply_conductor(ctx, solver, feature_spec, values, selection):
    drive = values['drive']
    value = values['voltage'] if drive == 'voltage' else values['charge'] if drive == 'charge' else 0.0
    return solver.add_conductor(feature_spec.name, to_host(ctx.domain_mask(selection.entities)), drive, value)


def _conductor_result(session, solver, conductor, feature_spec, options):
    return {'kind': 'table', 'columns': ['feature', 'drive', 'voltage', 'charge'],
            'units': ['', '', 'V', solver.charge_unit],
            'rows': [[conductor.name, conductor.drive, conductor.voltage, conductor.charge]],
            'voltage': conductor.voltage, 'charge': conductor.charge}


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"feature '{feature_spec.name}' needs exactly one point object, got {len(selection.objects)}")
    name = selection.objects[0]
    point = ctx.point_position(name) if solver.dimensions == 3 else ctx.point(name)
    return solver.add_probe(feature_spec.name, point)


def _probe_result(session, solver, probe, feature_spec, options):
    if not probe.values:
        raise ValueError(f"{feature_spec.name}: no solve yet (run a stationary study first)")
    names = list(probe.values)
    units = ['V' if name == 'V' else 'V/m' for name in names]
    return {'kind': 'table', 'columns': names, 'units': units, 'rows': [[probe.values[name] for name in names]],
            'point': probe.point.tolist(), **probe.values}


def _matrix_result(session, solver, marker, feature_spec, options):
    """solver.capacitance_matrix() as a table of both conventions (the chosen one first), the full matrices (keys
    capacitance, mutual_capacitance), unit, convention and the SPICE subcircuit of the Maxwell matrix (planar 2D per
    metre, written for 1 m)."""
    names, maxwell = solver.capacitance_matrix()
    unit = solver.capacitance_unit
    params = feature_spec.params if isinstance(feature_spec.params, dict) else {}
    convention = params.get('convention', 'maxwell')   # a choice: the raw value is the resolved one
    parts = [(maxwell, 'capacitance', unit, None), (mutual_from_maxwell(maxwell), 'mutual_capacitance', unit, None)]
    result = matrix_tables(names, parts if convention == 'maxwell' else parts[::-1])
    result.update(convention=convention, unit=unit)
    per_length = solver.dimensions == 2
    reference = ('the ground plane' if solver.ground_plane else
                 'none: planar 2D without a ground plane, the rows sum to 0' if per_length else 'infinity')
    comment = (f'{feature_spec.name}: Maxwell capacitance matrix of the conductors of electrostatics_bem '
               f"'{solver.name}'; pin {REFERENCE_PIN} = the reference ({reference})"
               + ('; planar 2D: per metre of depth, written for 1 m' if per_length else ''))
    result.update(node_subckt_export(feature_spec.name, names, model_check=model_check_of(solver.domain),
                                     capacitance=maxwell, per_length=per_length,
                                     length=1.0 if per_length else None, comment=comment))
    return result


def _create(ctx, physics_spec, values):
    from .solver_bem import ElectrostaticsBEMPhysics   # lazy: solver code at create only
    return ElectrostaticsBEMPhysics(ctx.domain, eps_r=values['eps_r'], panel_refinement=values['panel_refinement'],
                                    ground_plane=values['ground_plane'], ground_position=values['ground_position'],
                                    field_output=values['field_output'], method=values['method'],
                                    aca_tolerance=values['aca_tolerance'], max_panels=values['max_panels'],
                                    axisymmetric=is_axisymmetric(values))


# ---- validation (CPU only) ----
def _conductors(physics_spec) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == CONDUCTOR_FEATURE]


def _drive(feature) -> str:
    params = feature.params if isinstance(feature.params, dict) else {}
    return params.get('drive', 'voltage')


def _validate(vctx, physics_spec, settings_values):
    """A conductor; planar 2D without a ground plane: >= 2 conductors and a voltage-driven one (the gauge);
    axisymmetric: 2D only, the shared (r, z) rules (definition_helpers.axisymmetric_issues); no model mirror planes;
    scipy (the dense Cholesky and the ring kernel's elliptic integrals; planar / 3D method aca needs numpy only)."""
    path = ('physics', physics_spec.name)
    if not settings_values:
        return []
    issues = []
    axisymmetric = is_axisymmetric(settings_values)
    conductors = _conductors(physics_spec)
    if vctx.spec.is_3d and axisymmetric:
        issues.append(Issue('error', path, "geometry 'axisymmetric' needs a 2D model; use 'planar' in 3D"))
    elif axisymmetric:
        issues.extend(axisymmetric_issues(vctx, physics_spec, path, TYPE_NAME))
    if not conductors:
        issues.append(Issue('error', path, 'no conductor: select the conductor domains with conductor features'))
    elif not vctx.spec.is_3d and not axisymmetric and not settings_values.get('ground_plane'):
        if len(conductors) < 2:
            issues.append(Issue('error', path, 'a single isolated conductor in planar 2D has no finite capacitance '
                                               '(its potential grows like ln r): add a second conductor or the '
                                               'ground plane'))
        if not any(_drive(feature) == 'voltage' for feature in conductors):
            issues.append(Issue('error', path, 'planar 2D without a ground plane needs a voltage-driven conductor '
                                               '(the total charge is held at 0; the voltages set the level)'))
    try:
        planes = mirror_faces(vctx.spec)
    except (ValueError, KeyError, TypeError):
        planes = {}
    if planes:
        issues.append(Issue('error', path, f"model mirror planes ({', '.join(sorted(planes))}) are not supported by "
                                           'electrostatics_bem (the boundary elements see the whole structure): draw '
                                           'the whole structure; a grounded plane is the ground_plane setting'))
    if axisymmetric and not scipy_available():
        issues.append(Issue('error', path, 'axisymmetric electrostatics_bem evaluates its ring kernel with scipy '
                                           '(elliptic integrals), which is not installed: pip install scipy',
                            missing_package='scipy'))
    elif settings_values.get('method') != 'aca' and not scipy_available():
        issues.append(Issue('error', path, 'electrostatics_bem factorises the dense matrix with scipy, which is not '
                                           "installed: pip install scipy (or set method 'aca')",
                            missing_package='scipy'))
    return issues


def _validate_conductor(vctx, physics_spec, feature_spec, values):
    if feature_spec.selection and 'all' in feature_spec.selection:
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      "a conductor cannot be 'all': the dielectric around it is the unbounded exterior; select the "
                      'conductor domains')]
    return []


def _validate_matrix(vctx, physics_spec, feature_spec, values):
    """One per physics; at least one conductor; conductor names the subcircuit cannot take (warnings)."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    matrices = [feature.name for feature in physics_spec.features if feature.enabled and feature.type == MATRIX_FEATURE]
    if matrices and matrices[0] != feature_spec.name:
        issues.append(Issue('error', path, f"one {MATRIX_FEATURE} per physics: '{matrices[0]}' already computes it"))
    names = [feature.name for feature in _conductors(physics_spec)]
    if not names:
        issues.append(Issue('error', path, f'{MATRIX_FEATURE} needs at least one enabled conductor feature'))
    return issues + subckt_pin_issues(path, names)


# ---- scalar outputs ----
def _scalar_outputs(settings_values, physics_spec):
    """electric_energy, then charge_ / voltage_<feature> per enabled conductor (non-identifier names skipped:
    validation reports them at the feature)."""
    names = ['electric_energy']
    for feature in _conductors(physics_spec):
        if is_identifier(feature.name):
            names += [f'charge_{feature.name}', f'voltage_{feature.name}']
    return tuple(names)


_SCALAR_OUTPUTS_HELP = (
    'electric_energy (J; planar 2D J/m) = v . q / 2 of the conductors; charge_<feature> (C; planar 2D C/m) and '
    'voltage_<feature> (V) per enabled conductor of the last solve (axisymmetric: whole bodies, J and C). Example '
    'derived value {"name": "C_wire", "expression": "electrostatics_bem_charge_wire / '
    'electrostatics_bem_voltage_wire"} = the capacitance of a lone 3D or axisymmetric conductor to infinity.')


# ---- estimates ----
def _surface_size(context, three_d) -> float:
    """Upper bound of the conductor surfaces: 3D area [m^2] (a sphere's area, else the bounding-box surface), 2D
    perimeter [m] (the bounding-box perimeter), summed over the conductors' domain objects (0 when the geometry does
    not resolve: validate reports it)."""
    from ...model.geometry import domain_object_boxes, domain_size_z, resolve_geometry, z_extent
    spec = context.spec
    try:
        shapes = resolve_geometry(spec, context.parameters, errors={})
    except (ValueError, KeyError, TypeError):
        return 0.0
    lists = [feature.selection for feature in _conductors(context.physics_spec)]
    size_z = domain_size_z(spec, context.parameters) if three_d else None
    total, seen = 0.0, set()
    for name, (x0, y0, x1, y1) in domain_object_boxes(spec, shapes, lists, skip_all=True):
        if name in seen:
            continue
        seen.add(name)
        shape = shapes[name]
        if not three_d:
            total += (2.0 * math.pi * float(shape.values['r']) if shape.kind == 'circle'
                      else 2.0 * ((x1 - x0) + (y1 - y0)))
            continue
        if shape.kind == 'sphere':
            total += 4.0 * math.pi * float(shape.values['r']) ** 2
            continue
        z0, z1 = z_extent(name, shapes)
        if not (math.isfinite(z0) and math.isfinite(z1)):
            z0, z1 = 0.0, size_z
        a, b, c = x1 - x0, y1 - y0, max(z1 - z0, 0.0)
        total += 2.0 * (a * b + b * c + c * a)
    return total


def _panel_count(settings_values, mesh, context) -> float:
    """Panels bound: 3D 4^panel_refinement x the surface bound / the face area at the smallest element size; 2D
    2^panel_refinement x the conductors' outline edges of the built mesh (before it their perimeter bound / the
    smallest element size)."""
    spacing = float(getattr(mesh, 'dx_min', 0.0) or 0.0)
    if not spacing > 0.0:
        return 0.0
    level = settings_values['panel_refinement']
    if mesh.kind == TETRAHEDRON_MESH:
        return 4.0 ** level * _surface_size(context, True) / (_FACE_AREA * spacing * spacing)
    outline = getattr(mesh, 'outline_edges', None) or {}
    from ...model.geometry import expand_entities
    names = set()
    for feature in _conductors(context.physics_spec):
        try:
            names.update(name for name in expand_entities(context.spec, feature.selection) if name != 'all')
        except (ValueError, KeyError, TypeError):
            continue
    if names and all(name in outline for name in names):
        edges = float(sum(outline[name] for name in names))
    else:
        edges = _surface_size(context, False) / spacing
    return 2.0 ** level * edges


def _counts(settings_values, mesh, context) -> tuple:
    """(panels, conductors, dimensions, method) of the estimates (method: solver_bem.resolve_method of the bound)."""
    panels = _panel_count(settings_values, mesh, context)
    return (panels, max(len(_conductors(context.physics_spec)), 1), 3 if mesh.kind == TETRAHEDRON_MESH else 2,
            resolve_method(settings_values['method'], panels))


def _hmatrix_values(panels, dimensions, tolerance) -> dict:
    """float64 values of the H-matrix parts (fem.bem_hmatrix.values_per_panel x panels)."""
    return {part: panels * value for part, value in values_per_panel(dimensions, panels, tolerance).items()}


def _memory_estimate(settings_values, mesh, context):
    """Device: the per-element state fields. Host: the panels; dense: the single-layer matrix (factored in place),
    the conductor columns and right-hand sides, the dense-block temporaries; aca: the H-matrix parts (near blocks,
    padded diagonal blocks and their inverses, far factors at the model rank: an upper estimate, the recompressed
    ranks are lower), the CG vectors, an ACA batch's factor arrays and gathers, and with fast field sums
    (solver_bem.fast_field) their point tree, outputs and ACA batch (panel count bounded, uncalibrated)."""
    if mesh.kind not in _GRIDS:
        return MemoryEstimate()
    panels, conductors, dimensions, method = _counts(settings_values, mesh, context)
    names = state_names(dimensions)
    geometry = int(FLOAT64_BYTES * panels * (dimensions * dimensions + dimensions + 4))
    if method == 'dense':
        solve = (('dense single-layer matrix (bounded panels; Cholesky in place)', int(FLOAT64_BYTES * panels ** 2)),
                 (f'conductor columns and right-hand sides ({conductors} x 2 float64 per panel)',
                  int(2 * FLOAT64_BYTES * panels * conductors)),
                 ('dense block temporaries', int(_BLOCK_ARRAYS * FLOAT64_BYTES * min(CHUNK_VALUES, panels * panels))))
    else:
        tolerance = settings_values['aca_tolerance']
        values = _hmatrix_values(panels, dimensions, tolerance)
        rank = aca_rank_model(dimensions, tolerance)
        solve = (('H-matrix near blocks (exact entries)', int(FLOAT64_BYTES * values['near'])),
                 ('H-matrix diagonal leaf blocks and block-Jacobi inverses (padded)',
                  int(FLOAT64_BYTES * values['diagonal'])),
                 (f'H-matrix far blocks (ACA factors, model rank {rank})', int(FLOAT64_BYTES * values['far'])),
                 (f'CG vectors and conductor columns ({conductors} x 7 float64 per panel)',
                  int(7 * FLOAT64_BYTES * panels * conductors)),
                 ('ACA batch factors and entry temporaries',
                  int(FLOAT64_BYTES * (4 * rank * min(panels, ACA_BATCH_VALUES)
                                       + _BLOCK_ARRAYS * min(CHUNK_VALUES, panels * panels)))))
        points = float(mesh.n_elements)
        if settings_values['field_output'] and fast_field(method, points, panels):
            solve += ((f'field point sums: point cluster tree and outputs ({3 + 4 * dimensions} float64 per point), an '
                       'ACA batch', int(FLOAT64_BYTES * ((3 + 4 * dimensions) * points
                                                         + 4 * rank * ACA_BATCH_VALUES
                                                         + _FIELD_ARRAYS * min(CHUNK_VALUES, points * panels)))),)
    return MemoryEstimate.from_items(
        ((f'element state ({len(names)} x float32)', len(names) * FLOAT32_BYTES * int(mesh.n_elements)),),
        host_items=(('boundary panels (corners, centroids, sizes, owners)', geometry), *solve))


def _cg_iterations(panels, dimensions, tolerance) -> int:
    """A priori CG iterations of the block-Jacobi H-matrix solve (recipe above)."""
    kappa = max(panels / LEAF_SIZE, 1.0) ** (1.0 / (dimensions - 1))
    return max(1, math.ceil(0.5 * math.sqrt(kappa) * math.log(2.0 / (CG_TOLERANCE_FACTOR * tolerance))))


def elliptic_parts(functions) -> tuple:
    """() for no ring kernel values, else the te.BesselFunctions part of `functions` complete elliptic integrals
    (recipe above; one numpy call per CHUNK_VALUES)."""
    if not functions > 0.0:
        return ()
    return (te.BesselFunctions(_ELLIPTIC_PER_BESSEL * functions, launches=max(1, math.ceil(functions / CHUNK_VALUES))),)


def _listed_work(panels, dimensions, ring) -> tuple:
    """(host bytes, ring kernel values) of the listed near pairs of a Galerkin assembly (recipe above): flat panels
    the analytic inner integrals and product rules per tier (RULE_POINTS), ring panels the outer points x the inner
    'ring' rule per tier (RING_RULE_POINTS) and the product rules, every point a kernel value."""
    listed = _listed_per_panel(dimensions)
    if ring:
        points = RING_RULE_POINTS
        inner = panels * (listed['touch'] * points['touch'] + listed['near'] * points['near'] + points['self'])
        product = panels * listed['middle'] * points['middle']
        return _RING_ARRAYS * FLOAT64_BYTES * inner + _PRODUCT_BYTES * product, inner + product
    points = RULE_POINTS[dimensions]
    analytic = panels * (listed['touch'] * points['touch'] + listed['near'] * points['near']
                         + (points['self'] if dimensions == 3 else 0))
    product = panels * listed['middle'] * points['middle']
    return _ANALYTIC_BYTES[dimensions] * analytic + _PRODUCT_BYTES * product, 0.0


def _hmatrix_time_items(panels, conductors, dimensions, tolerance, listed_stream, counters, listed_ring=None) -> list:
    """The H-matrix assembly (near blocks, ACA far blocks, block-Jacobi factors) and the CG iterations (recipe
    above); listed_ring: ring panels, the listed pairs' kernel values (None: flat panels)."""
    values = _hmatrix_values(panels, dimensions, tolerance)
    rank = aca_rank_model(dimensions, tolerance)
    near_leaves = near_leaf_count(dimensions, ETA)
    levels = max(math.log2(max(panels, 1.0) / LEAF_SIZE), 0.0)
    leaves = 2.0 * panels / LEAF_SIZE
    extent = panels * near_leaves * levels
    steps = 2.0 * rank * math.ceil(extent / ACA_BATCH_VALUES)
    generated = values['near'] + 0.5 * values['diagonal'] + values['far']
    stream = (_BLOCK_ARRAYS * FLOAT64_BYTES * generated + listed_stream + 3.0 * rank * FLOAT64_BYTES * values['far'])
    far_blocks = 2.0 * panels * near_leaves / LEAF_SIZE
    ring = () if listed_ring is None else elliptic_parts(generated + listed_ring)
    setup = te.TimeItem('H-matrix (exact near blocks, ACA far blocks) and block-Jacobi factors', 'setup', 1, 'exact',
                        (te.HostStream(stream),
                         te.DenseFlops(4.0 * panels * LEAF_SIZE ** 2 + _RECOMPRESS_FLOPS * rank * values['far'],
                                       host=True),
                         numpy_calls(_ACA_STEP_CALLS * steps + 10.0 * leaves + 4.0 * far_blocks), *ring),
                        counter=counters + ('assemblies',), seconds_counter=counters + ('assembly_seconds',))
    stored = 2.0 * values['far'] + 2.0 * values['near'] + values['diagonal']
    iteration = (te.HostStream(FLOAT64_BYTES * stored), te.DenseFlops(2.0 * conductors * stored, host=True),
                 numpy_calls(_CG_CALLS_PER_CLUSTER * (2.0 * 2.0 * leaves + 2.0 * leaves) + 20.0))
    solve = te.TimeItem('conductor columns by block-Jacobi CG on the H-matrix', 'iteration',
                        _cg_iterations(panels, dimensions, tolerance), 'guess', iteration, limit=CG_MAX_ITERATIONS,
                        counter=counters + ('cg_iterations',), seconds_counter=counters + ('cg_seconds',))
    return [setup, solve]


def _fast_field_parts(points, panels, dimensions, tolerance, ring=False) -> tuple:
    """Time parts of the H-matrix field sums at `points` points (recipe above; ring: two elliptic integrals per
    evaluated pair)."""
    rank = aca_rank_model(dimensions, tolerance)
    near_leaves = near_leaf_count(dimensions, ETA)
    point_levels = max(math.log2(max(points, 1.0) / LEAF_SIZE), 0.0)
    panel_levels = max(math.log2(max(panels, 1.0) / LEAF_SIZE), 0.0)
    near_pairs = points * min(panels, near_leaves * LEAF_SIZE)
    extent = near_leaves * ((dimensions + 1) * points * point_levels + panels * panel_levels)
    far_pairs = rank * near_leaves * (points * point_levels + panels * panel_levels)
    stream = _FIELD_ARRAYS * FLOAT64_BYTES * (near_pairs + far_pairs) + 3.0 * rank * FLOAT64_BYTES * rank * extent
    steps = 2.0 * rank * math.ceil(extent / ACA_BATCH_VALUES)
    return (te.HostStream(stream),
            numpy_calls(_ACA_STEP_CALLS * steps + _NEAR_CHUNK_CALLS * math.ceil(near_pairs / CHUNK_VALUES) + 40),
            *(elliptic_parts(2.0 * (near_pairs + far_pairs)) if ring else ()))


def _time_estimate(settings_values, mesh, context):
    """Dense: one assembly + Cholesky per build (the far pairs' dense blocks over the lower triangle, the listed near
    pairs by tier, n^3 / 3 flops, the conductor columns); aca: the H-matrix assembly and the CG iterations
    (_hmatrix_time_items); per solve the field at the dielectric element centroids (field_output: elements x panels
    far sums, near pairs not counted; with solver_bem.fast_field the H-matrix point sums, _fast_field_parts);
    axisymmetric: the ring kernel's elliptic integrals of every far entry, listed pair point and field pair (recipe
    above). Panels bounded, uncalibrated."""
    if mesh.kind not in _GRIDS:
        return te.TimeEstimate(not_estimated=('electrostatics_bem on a rectangular-cell mesh',))
    panels, conductors, dimensions, method = _counts(settings_values, mesh, context)
    if not panels:
        return te.TimeEstimate(not_estimated=('electrostatics_bem panels (no conductor surface or element size)',))
    counters = ('solvers', context.name, 'counters')
    ring = is_axisymmetric(settings_values)
    listed_stream, listed_ring = _listed_work(panels, dimensions, ring)
    if method == 'dense':
        stream = _BLOCK_ARRAYS * FLOAT64_BYTES * 0.5 * panels * panels + listed_stream
        items = [te.TimeItem('single-layer matrix (dense blocks and near pairs) and Cholesky', 'setup', 1, 'exact',
                             (te.HostStream(stream),
                              te.DenseFlops(panels ** 3 / 3.0 + 2.0 * panels * panels * conductors, host=True),
                              numpy_calls(60), *(elliptic_parts(0.5 * panels * panels + listed_ring) if ring else ())),
                             counter=counters + ('assemblies',), seconds_counter=counters + ('assembly_seconds',))]
    else:
        items = _hmatrix_time_items(panels, conductors, dimensions, settings_values['aca_tolerance'], listed_stream,
                                    counters, listed_ring if ring else None)
    if settings_values['field_output']:
        field_points = float(mesh.n_elements)
        if fast_field(method, field_points, panels):
            parts = _fast_field_parts(field_points, panels, dimensions, settings_values['aca_tolerance'], ring)
            label = 'field at the dielectric element centroids (cluster trees, ACA far pairs)'
        else:
            parts = (te.HostStream(_FIELD_ARRAYS * FLOAT64_BYTES * field_points * panels), numpy_calls(40),
                     *(elliptic_parts(2.0 * field_points * panels) if ring else ()))
            label = 'field at the dielectric element centroids'
        items.append(te.TimeItem(label, 'solve', 1, 'bounded', parts, counter=counters + ('solves',),
                                 seconds_counter=counters + ('field_seconds',)))
    return te.TimeEstimate(tuple(items), not_estimated=('electrostatics_bem near pairs of the element field',))


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    if mesh_kind in _GRIDS:
        ring = (' (axisymmetric: rings, the edges on the axis are no surface)' if is_axisymmetric(settings_values)
                else '')
        return ('Boundary elements on the surfaces of the selected conductors (constant charge per flat panel'
                f'{ring}); the mesh elements only carry the surfaces and show the field. Use geometry order 2 for '
                'curved conductors.', [])
    return 'Needs a triangle (2D) or tetrahedron (3D) mesh.', ['rectangular-cell meshes are not supported']


_CONDUCTOR_TEXT = ('The surface of the selected domains (every mesh face (3D) / edge (2D) between them and a '
                   'non-conductor element, split by panel_refinement) carries the unknown charge; the domains must be '
                   'closed inside the window (axisymmetric: they may lie against the axis x_lo, which is no surface), '
                   'and conductors may not touch each other. The later conductor feature wins a shared domain.')
_FEATURES = (
    FeatureType(CONDUCTOR_FEATURE, 'Conductor', 'domain_condition', 'domain', params=_CONDUCTOR_PARAMS,
                result_kind='table', apply=_apply_conductor, result=_conductor_result, validate=_validate_conductor,
                grids=_GRIDS,
                summary='A perfect conductor held at a voltage, left floating, or carrying a given charge.',
                description=('An equipotential conductor; each is one terminal of the capacitance matrix (in feature '
                             'order). Result: a table of drive, voltage [V] and charge [C; planar 2D C/m] of the last '
                             f'solve; scalars charge_<feature>, voltage_<feature>. {_CONDUCTOR_TEXT}')),
    FeatureType(MATRIX_FEATURE, 'Capacitance matrix', 'monitor', None, params=_MATRIX_PARAMS, result_kind='table',
                apply=apply_matrix_marker, result=_matrix_result, validate=_validate_matrix, grids=_GRIDS,
                summary='Capacitances between all conductors, plus a circuit file of the equivalent capacitor '
                        'network.',
                description=('Maxwell capacitance matrix C of the conductors (q = C v; F in 3D and axisymmetric, F/m '
                             'in planar 2D) from the kept conductor columns (no extra solve): the reference is '
                             'infinity (3D, axisymmetric) or the '
                             'ground plane; planar 2D without a ground plane holds the total charge at 0, so its '
                             'rows sum to 0 (only capacitances between conductors exist there). Mutual convention: '
                             'diagonal = the row sums (capacitance to the reference), off-diagonal = -C_ij. Result: '
                             "a table of (terminal_i, terminal_j) rows with both conventions (the 'convention' one "
                             'first), names, unit, convention, the full matrices (keys capacitance, '
                             f'mutual_capacitance) and a SPICE subcircuit of the Maxwell matrix (export_file '
                             f'<feature>.sub, {EXPORT_CLASH_NOTE}; export_text; pin {REFERENCE_PIN} = the '
                             'reference; planar 2D per metre written for 1 m). One per physics.')),
    FeatureType(PROBE_FEATURE, 'Potential probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                result_kind='table', apply=_apply_probe, result=_probe_result, validate=validate_points_inside,
                grids=_GRIDS,
                summary='The electric potential and field at a point.',
                description=('V [V], E components and |E| [V/m] at the point after the last solve, from the panel '
                             'charges (analytic near panels; no mesh interpolation): inside a conductor its potential '
                             'and E = 0, at or below the ground plane 0.')),
)

ELECTROSTATICS_BEM = PhysicsType(
    name=TYPE_NAME,
    label='Electrostatics, boundary elements',
    default_instance_name=INSTANCE_NAME,
    family='',
    group='electrical',
    summary='Capacitances of conductors in open space (one homogeneous insulator), from their surfaces only: no '
            'surrounding mesh or outer boundary needed. Planar 2D, axisymmetric (r, z) or 3D.',
    description='Laplace boundary elements (fem.bem_laplace and solver_bem module headers): a constant surface charge '
                'density on flat panels (3D: triangles, the mesh faces of the conductor surfaces split '
                '4^panel_refinement times on the curved P2 face; planar 2D: chords of the outline edges; axisymmetric '
                '(r, z), setting geometry: chords of the meridional outline edges standing for rings, the axis edges '
                'excluded), the Galerkin single-layer equation int_i V sigma = int_i phi (symmetric positive '
                'definite; kernel 1 / (4 pi eps r) in 3D, -ln(r) / (2 pi eps) in planar 2D, the ring kernel 2 K(m) / '
                '(pi R+) / (4 pi eps) with the complete elliptic integral K in axisymmetric, measure 2 pi r ds) with '
                'analytic inner integrals of the near pairs (Wilton potential of a flat triangle, closed-form segment '
                'integrals; ring panels: the logarithm subtracted analytically, the remainder by Gauss) and Gauss / '
                'centroid rules for far pairs, on the host (every backend): dense (8 n^2 bytes, Cholesky n^3 / 3 '
                'flops) or, beyond '
                f'{AUTO_DENSE_PANELS:,} panels (setting method), a hierarchical matrix with adaptive cross '
                'approximation of far cluster pairs (~n log n memory) solved by block-Jacobi conjugate gradients; '
                'refused beyond the panel limit or the free host memory. One solve per conductor gives the Maxwell '
                'capacitance matrix; conductors are '
                'voltage, floating or charge driven. Reference: infinity in 3D and axisymmetric, the optional ground '
                'plane (image '
                'panels, sign -1); planar 2D without one holds the total charge at 0 (the potential at infinity is '
                'the free constant; a lone 2D conductor has no capacitance: refused). Outputs: conductor voltages and '
                'charges, the capacitance matrix, the energy, the surface charge density per conductor element, V and '
                'E at probes and at the dielectric element centroids. The dielectric (setting eps_r) is homogeneous '
                'and unbounded: the materials are not read, the window and the elements outside the conductors are '
                'ignored (display only), conductors must be closed inside the window. Not here: several dielectrics '
                '(FEM-BEM), model mirror planes (refused; axisymmetric too: no symmetry images).',
    settings=_SETTINGS,
    features=_FEATURES,
    state_fields=tuple(FIELD_INFOS[name] for name in state_names(2)),
    output_fields=tuple(FIELD_INFOS.values()),
    supported_studies=(STATIONARY_STUDY,),
    default_study={'type': STATIONARY_STUDY},
    create=_create,
    validate=_validate,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    dimensions=(2, 3),
    spaces_2d=('planar', 'axisymmetric'),
    space_settings=AXISYMMETRIC_SPACE_SETTINGS,
    backends=('gpu', 'cpu'),   # host numpy / scipy on both; the state fields on the Domain's array module
    grids=_GRIDS,
    mesh_method=_mesh_method,
    scalar_outputs=_scalar_outputs,
    scalar_outputs_help=_SCALAR_OUTPUTS_HELP,
)


def _selftest_cases():
    from .selftests_bem import BEM_SELFTEST_CASES
    return BEM_SELFTEST_CASES


def register(registry):
    """The electrostatics_bem type, then its selftest loader."""
    registry.register_physics(ELECTROSTATICS_BEM)
    registry.register_selftests(_selftest_cases)
