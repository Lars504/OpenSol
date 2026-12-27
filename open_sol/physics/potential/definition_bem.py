"""Model-layer definition of the 'electrostatics_bem' physics type (capacitance extraction of conductors in an
unbounded homogeneous dielectric, optionally with dielectric bodies in it, by boundary elements on the conductor (and
interface) surfaces of a triangle (planar or axisymmetric (r, z) 2D) or tetrahedron (3D) mesh: settings, conductor /
mirror plane / capacitance matrix / probe / force features, validation, estimates)
and its selftest loader; registered by physics/potential/definition.register."""
import math

from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.circuit_export import REFERENCE_PIN
from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT32_BYTES, FLOAT64_BYTES, MemoryEstimate
from ...core.mirror import mirror_faces
from ...core.model_check import model_check_of
from ...fem.bem_coupling import exterior_flops, exterior_pair_bytes, exterior_ring_functions
from ...fem.bem_hmatrix import (ACA_BATCH_VALUES, CG_MAX_ITERATIONS, CG_TOLERANCE_FACTOR, ETA, LEAF_SIZE,
                                 aca_rank_model, near_leaf_count, values_per_panel)
from ...fem.bem_regions import region_solve_bytes
from ...fem.bem_laplace import CHUNK_VALUES, FAR_FACTOR, NEAR_FACTOR, RING_RULE_POINTS, RULE_POINTS, TOUCH_FACTOR
from ...model.definition_bem_exterior import elliptic_parts
from ...model.definition_force import force_scalars_help, with_force_scalars
from ...model.definition_helpers import (AXISYMMETRIC_SPACE_SETTINGS, EXPORT_CLASH_NOTE, apply_matrix_marker,
                                         axisymmetric_issues, geometry_param, is_axisymmetric, merged_materials,
                                         mirror_feature_issues, numpy_calls, optional_material_param, plain_number,
                                         spec_merged_materials, static_permittivity_param, validate_points_inside)
from ...model.expressions import is_identifier
from ...model.schema import (STATIONARY_STUDY, FeatureType, Issue, Param, PhysicsType, feature_path,
                             known_physics)
from ...solvers.sparse_direct import scipy_available
from .definition_matrices import matrix_tables, node_subckt_export, subckt_pin_issues
from .definition_terminals import MATRIX_CONVENTIONS
from .definition_unset import ELECTROSTATICS_BEM_UNSET_VALUES
from .forces_bem import BEM_FORCE_FEATURE, force_memory_items, force_time_items
from .solver import POTENTIAL_PROPERTY_ARRAYS
from .solver_bem import (ACA_TOLERANCE, AUTO_DENSE_PANELS, DIELECTRICS, DRIVES, FAST_FIELD_PAIRS, FIELD_INFOS,
                         FROM_MATERIALS, HOMOGENEOUS, MAX_PANELS, MAX_REFINEMENT, MAX_REGIONS, METHODS,
                         PERMITTIVITY_ARRAYS, fast_field, resolve_method, state_names)
from .terminal_network import mutual_from_maxwell

TYPE_NAME = 'electrostatics_bem'   # = selftests_bem.TYPE_NAME (selftests never import this)
INSTANCE_NAME = 'electrostatics_bem'
CONDUCTOR_FEATURE = 'conductor'
MATRIX_FEATURE = 'capacitance_matrix'
PROBE_FEATURE = 'potential_probe'
SYMMETRY_FEATURE, ANTISYMMETRY_FEATURE = 'symmetry', 'antisymmetry'   # core.mirror.MIRROR_FEATURES of the type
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
# ellipkm1; the field also ellipe), priced by model.definition_bem_exterior.elliptic_parts: the far entries (dense: the
# lower triangle, aca: the generated values), the listed pairs per tier (RING_RULE_POINTS: outer points x the 'ring'
# inner rule), the field sums (two per point and panel); an inner ring integral streams
# ~_RING_ARRAYS float64 arrays per inner point.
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
        'capacitance); model mirror planes: z planes (y_lo, y_hi) only',
        'capacitances and charges are per metre of depth.',
        'Capacitances and charges are those of the whole round bodies.',
        axis_text='a conductor drawn against it continues across it: no panel there',
        axis_tip='A conductor that reaches the axis is drawn against the left edge; that edge is not part of its '
                 'surface.'),
    Param('eps_r', 'float', 1.0, label='Relative permittivity', unit='1', min=0.0, min_exclusive=True,
          help='Relative permittivity of the unbounded dielectric around the conductors (vacuum / air 1). '
               "dielectrics 'homogeneous': it fills all space and the model materials are not read. 'materials': the "
               'medium beyond the window; the part of the window around the dielectric bodies must have the same '
               'eps_dc.',
          tip='Permittivity of the medium around the conductors, relative to vacuum.'),
    Param('dielectrics', 'choice', HOMOGENEOUS, label='Dielectrics', choices=DIELECTRICS,
          choice_labels=((HOMOGENEOUS, 'One medium everywhere'), (FROM_MATERIALS, 'Bodies from the materials')),
          help="homogeneous: eps_r everywhere, material properties not read. materials: every element takes its "
               "material's isotropic eps_dc (unset = 1; the conductors' own is not read); each connected body whose "
               'eps_dc differs from eps_r is a dielectric region bounded by panels on its mesh faces (3D) / edges '
               '(2D), split by panel_refinement like the conductors. Symmetric multi-region boundary elements (P1 '
               'potential on the interfaces, one Steklov block per region: fem.bem_regions): charges and capacitances '
               'are those of the free charge, a floating or isolated body stays exactly neutral at any permittivity '
               'ratio. Planar, axisymmetric and 3D; dense only (method aca refused; several dense blocks, so ~3-5 x '
               'the work of a homogeneous model of the same panels). Refused: an anisotropic eps_dc, more than '
               f'{MAX_REGIONS} bodies (graded or field-dependent values: use electrostatics), a body crossing the '
               'ground plane, and (overridable) a body cut by the outer edge of the mesh other than at a mirror or '
               'ground plane or the axis. The field inside a body of permittivity ratio q has ~q x the relative '
               'error of the field outside.',
          tip='What fills the space between the conductors:\n\n- One medium everywhere: the relative permittivity '
              'above, whatever materials are assigned.\n- Bodies from the materials: insulators such as a substrate '
              'or a coating with their own static relative permittivity, in the medium above.'),
    Param('panel_refinement', 'int', 0, label='Panel refinement', min=0, max=MAX_REFINEMENT,
          help='3D: each mesh face of a conductor surface is split into 4^level flat panels on the (curved, '
               'geometry_order 2) face; planar 2D: each mesh edge into 2^level chords of the curved edge. The surface '
               'resolution independent of the element size, one constant charge density per panel (capacitance error '
               "~ panel size^2 on curved surfaces); dielectrics 'materials' splits the interfaces alike. Panels "
               'grow 4x (2D 2x) per level, the dense matrix 16x (4x), the factorisation 64x (8x).',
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
_PERMITTIVITY_NAMES = ('eps_dc', 'eps_dc_xx', 'eps_dc_yy', 'eps_dc_zz', 'eps_dc_xy')
_CONDUCTOR_PARAMS = (
    Param('drive', 'choice', 'voltage', label='Drive', choices=DRIVES, choice_labels=_DRIVE_LABELS,
          help="voltage: the conductor is held at 'voltage'. floating: an isolated conductor with net charge 0. "
               "charge: a conductor carrying the total charge 'charge'. floating / charge: the potential is solved "
               '(3D and axisymmetric: relative to infinity, or to the ground plane). Planar 2D without a ground '
               'or antisymmetry plane needs a voltage-driven conductor (the total charge is held at 0, the potential '
               'at infinity is free).',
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
               'planar 2D per metre of depth [C/m]; a conductor cut by a symmetry plane: of the unfolded one.',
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
    per_length = solver.dimensions == 2 and not solver.axisymmetric
    odd = [face for face, sign in sorted(solver.mirror_signs.items()) if sign < 0]
    planes = [*(['the ground plane'] if solver.ground_plane else []),
              *([f"the antisymmetry plane {', '.join(odd)}"] if odd else [])]
    reference = (' and '.join(planes) if planes else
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
    solver = ElectrostaticsBEMPhysics(ctx.domain, eps_r=values['eps_r'], panel_refinement=values['panel_refinement'],
                                      ground_plane=values['ground_plane'], ground_position=values['ground_position'],
                                      field_output=values['field_output'], method=values['method'],
                                      aca_tolerance=values['aca_tolerance'], max_panels=values['max_panels'],
                                      axisymmetric=is_axisymmetric(values), dielectrics=values['dielectrics'])
    planes = mirror_faces(ctx.spec, physics_spec.name)
    if planes:
        solver.set_mirror_faces(planes)
    return solver


# ---- validation (CPU only) ----
def _conductors(physics_spec) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == CONDUCTOR_FEATURE]


def _drive(feature) -> str:
    params = feature.params if isinstance(feature.params, dict) else {}
    return params.get('drive', 'voltage')


def _plane_issues(planes, settings_values, axisymmetric, three_d, path) -> list:
    """Image planes: one per axis (model mirror planes {face: sign} and the ground plane), axisymmetric: z planes."""
    issues = []
    radial = sorted(face for face in planes if axisymmetric and face[0] == 'x')
    if radial:
        issues.append(Issue('error', path, f"model mirror plane {', '.join(radial)} (r = const) has no image in a body "
                                           'of revolution: an axisymmetric electrostatics_bem mirrors in z planes '
                                           '(y_lo, y_hi) only'))
    axes = [face[0] for face in planes]
    ground_axis = 'z' if three_d else 'y'
    if settings_values.get('ground_plane'):
        axes.append(ground_axis)
    doubled = sorted({axis for axis in axes if axes.count(axis) > 1})
    if doubled:
        ground = ' and the ground plane' if ground_axis in doubled and settings_values.get('ground_plane') else ''
        issues.append(Issue('error', path, f"two parallel planes along {', '.join(doubled)} (model mirror planes "
                                           f"{', '.join(sorted(planes))}{ground}) would need infinitely many images: "
                                           'keep one plane per axis'))
    return issues


def _dielectric_issues(vctx, physics_spec, settings_values, path) -> list:
    """dielectrics 'materials': method, one isotropic eps_dc per material (values that are numbers; the solver checks
    the rest), the eps_dc of the window background against eps_r. 'homogeneous': a warning for a user-set eps_dc on a
    domain that is no conductor, which nothing reads."""
    conductors = set()
    for feature in _conductors(physics_spec):
        conductors.update(_expanded(vctx.spec, feature.selection))
    issues, materials = [], []
    for material, properties, _ in merged_materials(vctx):
        entities = [name for name in _expanded(vctx.spec, material.selection) if name not in conductors]
        if properties is not None and entities:
            materials.append((material, properties, entities))
    if settings_values.get('dielectrics') != FROM_MATERIALS:
        read_elsewhere = any(param.name == 'eps_dc' for other, other_type in known_physics(vctx.spec, vctx.registry)
                             if other.type != TYPE_NAME for param in other_type.material_properties)
        unread = [] if read_elsewhere else [
            material.name for material, _, _ in materials
            if isinstance(material.properties, dict) and any(material.properties.get(name) is not None
                                                             for name in _PERMITTIVITY_NAMES)]
        if unread:
            issues.append(Issue('warning', path, f"eps_dc of material {', '.join(map(repr, unread))} is not "
                                                 f"read: dielectrics '{HOMOGENEOUS}' fills all space with eps_r (set "
                                                 f"dielectrics to '{FROM_MATERIALS}' for dielectric bodies)"))
        return issues
    if settings_values.get('method') == 'aca':
        issues.append(Issue('error', path, "method 'aca' solves the homogeneous dielectric only: use 'dense' or 'auto' "
                                           f"with dielectrics '{FROM_MATERIALS}'"))
    background = 1.0
    components = ('eps_dc_xx', 'eps_dc_yy', 'eps_dc_zz') if vctx.spec.is_3d else ('eps_dc_xx', 'eps_dc_yy')
    for material, properties, entities in materials:
        isotropic = properties.get('eps_dc')
        raw = [properties.get(name) if properties.get(name) is not None else isotropic for name in components]
        values = [1.0 if value is None else plain_number(value, vctx.parameters) for value in raw]
        cross = plain_number(properties.get('eps_dc_xy'), vctx.parameters)
        if (None not in values and len(set(values)) > 1) or cross:
            issues.append(Issue('error', ('material', material.name),
                                f"anisotropic eps_dc: electrostatics_bem '{physics_spec.name}' takes one eps_dc per "
                                'body (use the electrostatics type for anisotropic dielectrics)'))
        elif 'all' in entities:
            background = values[0]
    medium = settings_values.get('eps_r')
    if background is not None and medium is not None and not math.isclose(background, medium, rel_tol=1e-6):
        issues.append(Issue('warning', path, f'the window outside every material body has eps_dc {background:g}, space '
                                             f'beyond the window eps_r {medium:g}: where that background reaches the '
                                             'outer edge of the mesh the build refuses it as a cut dielectric body '
                                             "(set eps_r, or the eps_dc of a material on 'all', to the same value)"))
    return issues


def _expanded(spec, selection) -> list:
    from ...model.geometry import expand_entities
    try:
        return list(expand_entities(spec, selection))
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return []


def _validate(vctx, physics_spec, settings_values):
    """A conductor; planar 2D without a ground or antisymmetry plane: >= 2 conductors and a voltage-driven one (the
    gauge); axisymmetric: 2D only, the shared (r, z) rules (definition_helpers.axisymmetric_issues); the image planes
    (_plane_issues) and dielectric bodies (_dielectric_issues); scipy (the dense Cholesky and the
    ring kernel's elliptic integrals; planar / 3D method aca needs numpy only)."""
    path = ('physics', physics_spec.name)
    if not settings_values:
        return []
    issues = []
    axisymmetric = is_axisymmetric(settings_values)
    conductors = _conductors(physics_spec)
    try:
        planes = mirror_faces(vctx.spec, physics_spec.name)
    except (ValueError, KeyError, TypeError):
        planes = {}
    grounded = bool(settings_values.get('ground_plane')) or -1 in planes.values()
    if vctx.spec.is_3d and axisymmetric:
        issues.append(Issue('error', path, "geometry 'axisymmetric' needs a 2D model; use 'planar' in 3D"))
    elif axisymmetric:
        issues.extend(axisymmetric_issues(vctx, physics_spec, path, TYPE_NAME))
    if not conductors:
        issues.append(Issue('error', path, 'no conductor: select the conductor domains with conductor features'))
    elif not vctx.spec.is_3d and not axisymmetric and not grounded:
        if len(conductors) < 2:
            issues.append(Issue('error', path, 'a single isolated conductor in planar 2D has no finite capacitance '
                                               '(its potential grows like ln r): add a second conductor, the '
                                               'ground plane or an antisymmetry plane'))
        if not any(_drive(feature) == 'voltage' for feature in conductors):
            issues.append(Issue('error', path, 'planar 2D without a ground or antisymmetry plane needs a '
                                               'voltage-driven conductor '
                                               '(the total charge is held at 0; the voltages set the level)'))
    issues.extend(_plane_issues(planes, settings_values, axisymmetric, vctx.spec.is_3d, path))
    issues.extend(_dielectric_issues(vctx, physics_spec, settings_values, path))
    if axisymmetric and not scipy_available():
        issues.append(Issue('error', path, 'axisymmetric electrostatics_bem evaluates its ring kernel with scipy '
                                           '(elliptic integrals), which is not installed: pip install scipy',
                            missing_package='scipy'))
    elif settings_values.get('method') != 'aca' and not scipy_available():
        issues.append(Issue('error', path, 'electrostatics_bem factorises the dense matrix with scipy, which is not '
                                           "installed: pip install scipy (or set method 'aca')",
                            missing_package='scipy'))
    return issues


def _validate_mirror(vctx, physics_spec, feature_spec, values):
    """symmetry / antisymmetry: the shared mirror-feature rules (definition_helpers.mirror_feature_issues)."""
    return mirror_feature_issues(vctx, physics_spec, feature_spec, _SETTINGS)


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
    'voltage_<feature> (V) per enabled conductor of the last solve (axisymmetric: whole bodies, J and C; free charge '
    'with dielectric bodies; mirror planes: of the unfolded structure). Example '
    'derived value {"name": "C_wire", "expression": "electrostatics_bem_charge_wire / '
    'electrostatics_bem_voltage_wire"} = the capacitance of a lone 3D or axisymmetric conductor to infinity.')


# ---- estimates ----
def _surface_selections(context) -> list:
    """Selections whose surfaces carry panels: the conductors', with dielectrics 'materials' those of the materials
    setting an eps_dc too (without 'all': the background)."""
    lists = [feature.selection for feature in _conductors(context.physics_spec)]
    settings = context.physics_spec.settings if isinstance(context.physics_spec.settings, dict) else {}
    if settings.get('dielectrics') == FROM_MATERIALS:
        lists += [material.selection for material, properties, _ in spec_merged_materials(context.spec)
                  if properties and any(properties.get(name) is not None for name in _PERMITTIVITY_NAMES)]
    return lists


def _surface_size(context, three_d) -> float:
    """Upper bound of the panel surfaces (_surface_selections): 3D area [m^2] (a sphere's area, else the bounding-box
    surface), 2D perimeter [m] (the bounding-box perimeter), summed over their domain objects (0 when the geometry does
    not resolve: validate reports it)."""
    from ...model.geometry import domain_object_boxes, domain_size_z, resolve_geometry, z_extent
    spec = context.spec
    try:
        shapes = resolve_geometry(spec, context.parameters, errors={})
    except (ValueError, KeyError, TypeError):
        return 0.0
    lists = _surface_selections(context)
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
    names = set()
    for selection in _surface_selections(context):
        names.update(name for name in _expanded(context.spec, selection) if name != 'all')
    if names and all(name in outline for name in names):
        edges = float(sum(outline[name] for name in names))
    else:
        edges = _surface_size(context, False) / spacing
    return 2.0 ** level * edges


def _counts(settings_values, mesh, context) -> tuple:
    """(panels, conductors, dimensions, method) of the estimates (method: solver_bem.resolve_method of the bound;
    dielectrics 'materials': 'dense')."""
    panels = _panel_count(settings_values, mesh, context)
    method = 'dense' if _with_bodies(settings_values) else resolve_method(settings_values['method'], panels)
    return (panels, max(len(_conductors(context.physics_spec)), 1), 3 if mesh.kind == TETRAHEDRON_MESH else 2, method)


def _with_bodies(settings_values) -> bool:
    return settings_values.get('dielectrics') == FROM_MATERIALS


def _region_sizes(panels, dimensions) -> list:
    """[(panels, P1 dofs)] per region of the dielectric estimate: the background and the bodies each at most every
    panel (a panel has two sides); dofs ~ panels (2D), panels / 2 (3D, a closed triangulation)."""
    dofs = panels * (0.5 if dimensions == 3 else 1.0)
    return [(panels, dofs)] * 2


def _image_sets(settings_values, spec, name) -> int:
    """Panel sets of the kernel sums: 2 per plane (model mirror planes, the ground plane)."""
    try:
        planes = len(mirror_faces(spec, name))
    except (ValueError, KeyError, TypeError):
        planes = 0
    return 2 ** (planes + bool(settings_values.get('ground_plane')))


def _hmatrix_values(panels, dimensions, tolerance) -> dict:
    """float64 values of the H-matrix parts (fem.bem_hmatrix.values_per_panel x panels)."""
    return {part: panels * value for part, value in values_per_panel(dimensions, panels, tolerance).items()}


def _memory_estimate(settings_values, mesh, context):
    """Device: the per-element state fields. Host: the panels; dense: the single-layer matrix (factored in place),
    the conductor columns and right-hand sides, the dense-block temporaries; aca: the H-matrix parts (near blocks,
    padded diagonal blocks and their inverses, far factors at the model rank: an upper estimate, the recompressed
    ranks are lower), the CG vectors, an ACA batch's factor arrays and gathers, and with fast field sums
    (solver_bem.fast_field) their point tree, outputs and ACA batch; the panels outside a force body with their images
    (panel count bounded, uncalibrated)."""
    if mesh.kind not in _GRIDS:
        return MemoryEstimate()
    panels, conductors, dimensions, method = _counts(settings_values, mesh, context)
    names = state_names(dimensions)
    geometry = int(FLOAT64_BYTES * panels * (dimensions * dimensions + dimensions + 4))
    if _with_bodies(settings_values):
        sizes = _region_sizes(panels, dimensions)
        solve = (('dielectric regions: dense Steklov build of the largest, kept flux maps, reduced matrix (bounded '
                  'panels)', int(region_solve_bytes(sizes, sizes[0][1] + conductors))),
                 (f'charge density columns ({conductors} x 2 float64 per panel)',
                  int(2 * FLOAT64_BYTES * panels * conductors)))
    elif method == 'dense':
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
        host_items=(('boundary panels (corners, centroids, sizes, owners)', geometry), *solve,
                    *force_memory_items(context.physics_spec, panels, dimensions,
                                        _image_sets(settings_values, context.spec, context.physics_spec.name))))


def _cg_iterations(panels, dimensions, tolerance) -> int:
    """A priori CG iterations of the block-Jacobi H-matrix solve (recipe above)."""
    kappa = max(panels / LEAF_SIZE, 1.0) ** (1.0 / (dimensions - 1))
    return max(1, math.ceil(0.5 * math.sqrt(kappa) * math.log(2.0 / (CG_TOLERANCE_FACTOR * tolerance))))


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


def _hmatrix_time_items(panels, conductors, dimensions, tolerance, listed_stream, counters, listed_ring=None,
                        n_sets=1) -> list:
    """The H-matrix assembly (near blocks, ACA far blocks, block-Jacobi factors) and the CG iterations (recipe
    above); listed_ring: ring panels, the listed pairs' kernel values (None: flat panels); n_sets: panel sets of
    every generated entry (_image_sets)."""
    values = _hmatrix_values(panels, dimensions, tolerance)
    rank = aca_rank_model(dimensions, tolerance)
    near_leaves = near_leaf_count(dimensions, ETA)
    levels = max(math.log2(max(panels, 1.0) / LEAF_SIZE), 0.0)
    leaves = 2.0 * panels / LEAF_SIZE
    extent = panels * near_leaves * levels
    steps = 2.0 * rank * math.ceil(extent / ACA_BATCH_VALUES)
    generated = values['near'] + 0.5 * values['diagonal'] + values['far']
    stream = (n_sets * _BLOCK_ARRAYS * FLOAT64_BYTES * generated + listed_stream
              + 3.0 * rank * FLOAT64_BYTES * values['far'])
    far_blocks = 2.0 * panels * near_leaves / LEAF_SIZE
    ring = () if listed_ring is None else elliptic_parts(n_sets * generated + listed_ring)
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


def _fast_field_parts(n_sets, points, panels, dimensions, tolerance, ring=False) -> tuple:
    """Time parts of the H-matrix field sums of n_sets panel sets at `points` points (recipe above; ring: two
    elliptic integrals per evaluated pair)."""
    rank = aca_rank_model(dimensions, tolerance)
    near_leaves = near_leaf_count(dimensions, ETA)
    point_levels = max(math.log2(max(points, 1.0) / LEAF_SIZE), 0.0)
    panel_levels = max(math.log2(max(panels, 1.0) / LEAF_SIZE), 0.0)
    near_pairs = points * min(panels, near_leaves * LEAF_SIZE)
    extent = near_leaves * ((dimensions + 1) * points * point_levels + panels * panel_levels)
    far_pairs = rank * near_leaves * (points * point_levels + panels * panel_levels)
    stream = FLOAT64_BYTES * (n_sets * _FIELD_ARRAYS * (near_pairs + far_pairs) + 3.0 * rank * rank * extent)
    steps = 2.0 * rank * math.ceil(extent / ACA_BATCH_VALUES)
    return (te.HostStream(stream),
            numpy_calls(_ACA_STEP_CALLS * steps + _NEAR_CHUNK_CALLS * math.ceil(near_pairs / CHUNK_VALUES) + 40),
            *(elliptic_parts(2.0 * n_sets * (near_pairs + far_pairs)) if ring else ()))


def _dielectric_time_item(panels, dimensions, n_sets, ring, counters):
    """The Steklov blocks of the regions (_region_sizes) and the Cholesky of the interface matrix (fem.bem_regions)."""
    sizes = _region_sizes(panels, dimensions)
    flops = sum(exterior_flops(n_p, n_d, n_sets) + n_p * n_p * n_d for n_p, n_d in sizes) + sizes[0][1] ** 3 / 3.0
    stream = sum(exterior_pair_bytes(n_p, n_sets, ring) for n_p, _ in sizes)
    functions = sum(exterior_ring_functions(n_p, n_sets) for n_p, _ in sizes) if ring else 0.0
    return te.TimeItem('dielectric regions: Steklov blocks and interface Cholesky', 'setup', 1, 'exact',
                       (te.HostStream(stream), te.DenseFlops(flops, host=True), numpy_calls(200 * n_sets),
                        *elliptic_parts(functions)),
                       counter=counters + ('assemblies',), seconds_counter=counters + ('assembly_seconds',))


def _time_estimate(settings_values, mesh, context):
    """Dense: one assembly + Cholesky per build (the far pairs' dense blocks over the lower triangle, the listed near
    pairs by tier, n^3 / 3 flops, the conductor columns); aca: the H-matrix assembly and the CG iterations
    (_hmatrix_time_items); dielectric bodies: _dielectric_time_item; every kernel sum once per panel set
    (_image_sets); per solve the field at the dielectric element centroids (field_output: elements x panels
    far sums, near pairs not counted; with solver_bem.fast_field the H-matrix point sums, _fast_field_parts);
    axisymmetric: the ring kernel's elliptic integrals of every far entry, listed pair point and field pair (recipe
    above); the field sums of the force features (forces_bem.force_time_items). Panels bounded, uncalibrated."""
    if mesh.kind not in _GRIDS:
        return te.TimeEstimate(not_estimated=('electrostatics_bem on a rectangular-cell mesh',))
    panels, conductors, dimensions, method = _counts(settings_values, mesh, context)
    if not panels:
        return te.TimeEstimate(not_estimated=('electrostatics_bem panels (no conductor surface or element size)',))
    counters = ('solvers', context.name, 'counters')
    ring = is_axisymmetric(settings_values)
    listed_stream, listed_ring = _listed_work(panels, dimensions, ring)
    n_sets = _image_sets(settings_values, context.spec, context.name)
    if _with_bodies(settings_values):
        items = [_dielectric_time_item(panels, dimensions, n_sets, ring, counters)]
    elif method == 'dense':
        stream = n_sets * _BLOCK_ARRAYS * FLOAT64_BYTES * 0.5 * panels * panels + listed_stream
        items = [te.TimeItem('single-layer matrix (dense blocks and near pairs) and Cholesky', 'setup', 1, 'exact',
                             (te.HostStream(stream),
                              te.DenseFlops(panels ** 3 / 3.0 + 2.0 * panels * panels * conductors, host=True),
                              numpy_calls(60 * n_sets),
                              *(elliptic_parts(0.5 * n_sets * panels * panels + listed_ring) if ring else ())),
                             counter=counters + ('assemblies',), seconds_counter=counters + ('assembly_seconds',))]
    else:
        items = _hmatrix_time_items(panels, conductors, dimensions, settings_values['aca_tolerance'], listed_stream,
                                    counters, listed_ring if ring else None, n_sets)
    if settings_values['field_output']:
        field_points = float(mesh.n_elements)
        if fast_field(method, field_points, panels):
            parts = _fast_field_parts(n_sets, field_points, panels, dimensions, settings_values['aca_tolerance'], ring)
            label = 'field at the dielectric element centroids (cluster trees, ACA far pairs)'
        else:
            parts = (te.HostStream(n_sets * _FIELD_ARRAYS * FLOAT64_BYTES * field_points * panels), numpy_calls(40),
                     *(elliptic_parts(2.0 * n_sets * field_points * panels) if ring else ()))
            label = 'field at the dielectric element centroids'
        items.append(te.TimeItem(label, 'solve', 1, 'bounded', parts, counter=counters + ('solves',),
                                 seconds_counter=counters + ('field_seconds',)))

    def fast_parts(points, sources):
        return (_fast_field_parts(1, points, sources, dimensions, settings_values['aca_tolerance'], ring)
                if fast_field(method, points, sources) else None)
    forces = force_time_items(context.physics_spec, panels, conductors, n_sets, fast_parts,
                              elliptic_parts if ring else lambda count: ())
    return te.TimeEstimate(tuple(items + forces), not_estimated=(
        'electrostatics_bem near pairs of the element field', *(['near pairs of the body forces'] if forces else [])))


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    if mesh_kind in _GRIDS:
        bodies = (', and on those of the dielectric bodies (continuous potential)' if _with_bodies(settings_values)
                  else '')
        ring = (' (axisymmetric: rings, the edges on the axis are no surface)' if is_axisymmetric(settings_values)
                else '')
        return ('Boundary elements on the surfaces of the selected conductors (constant charge per flat panel'
                f'{ring}){bodies}; the mesh elements only carry the surfaces and show the field. Use geometry order 2 '
                'for curved conductors.', [])
    return 'Needs a triangle (2D) or tetrahedron (3D) mesh.', ['rectangular-cell meshes are not supported']


_CONDUCTOR_TEXT = ('The surface of the selected domains (every mesh face (3D) / edge (2D) between them and a '
                   'non-conductor element, split by panel_refinement) carries the unknown charge; the domains must be '
                   'closed inside the window (they may lie against the axis x_lo of an axisymmetric model or a '
                   'symmetry plane, where they continue and which is no surface; charges are then those of the whole '
                   'conductor), and conductors may not touch each other. The later conductor feature wins a shared '
                   'domain.')
_MIRROR_TEXT = (
    'Results are those of the unfolded structure: a conductor reaching the plane doubles its charge (charge drives '
    'give the total) and its capacitance row, so conductors of different reach make the matrix nonsymmetric (no SPICE '
    'export then); an image that does not touch its original is another conductor at the mirrored voltage, whose '
    'charge is not added; electric_energy doubles per plane. Fields unfold for display (Results.field(unfold=True)). '
    'One plane per axis, the ground plane included; axisymmetric: z planes (y_lo, y_hi) only.')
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
    BEM_FORCE_FEATURE,
    FeatureType(SYMMETRY_FEATURE, 'Symmetry', 'boundary_condition', 'boundary', allow_interior=False,
                validate=_validate_mirror, grids=_GRIDS,
                summary='Makes the selected domain edges mirror planes, so only half (or a quarter) of a structure '
                        'that is the same on both sides of them needs to be drawn.',
                description=('Even model mirror plane on outer faces (x_lo ... z_hi; core.mirror) by image panels of '
                             'sign +1: the mirrored conductors carry the same voltages and charges, no normal field '
                             'crosses the plane. A conductor (or dielectric body) drawn against the plane continues '
                             'in its image: its faces there are no panels. ' + _MIRROR_TEXT)),
    FeatureType(ANTISYMMETRY_FEATURE, 'Antisymmetry', 'boundary_condition', 'boundary', allow_interior=False,
                validate=_validate_mirror, grids=_GRIDS,
                summary='Makes the selected domain edges mirror planes at zero volts, across which the voltages '
                        'change sign, for the half of a structure driven oppositely on the two sides.',
                description=('Odd model mirror plane on outer faces (core.mirror) by image panels of sign -1: V = 0 in '
                             'the plane, the mirrored conductors carry the opposite voltages and charges (a balanced '
                             'pair drawn as one half). The plane is the reference potential, so a single planar 2D '
                             'conductor has a capacitance; numerically the ground_plane setting, except that the '
                             'other side exists: energies count it. A conductor touching it is a short (refused). '
                             + _MIRROR_TEXT)),
)

# eps_dc and its components (read with dielectrics 'materials'); bounds shared with every type that reads them
_PERMITTIVITY_HELP = ("Read with dielectrics 'materials': the permittivity of a dielectric body, unset = 1 (vacuum); "
                      'one isotropic value per body (components that differ are refused).')
_PERMITTIVITY_TIP = 'Relative permittivity for static fields; empty means vacuum, 1.'
_MATERIAL_PROPERTIES = (
    static_permittivity_param('eps_dc', 'Static relative permittivity', POTENTIAL_PROPERTY_ARRAYS['eps_dc'],
                              _PERMITTIVITY_HELP, _PERMITTIVITY_TIP),
    *(static_permittivity_param(f'eps_dc_{axis}{axis}', f'Static relative permittivity along {axis}',
                                POTENTIAL_PROPERTY_ARRAYS[f'eps_dc_{axis}{axis}'], f'Overrides eps_dc along {axis}. '
                                + _PERMITTIVITY_HELP, _PERMITTIVITY_TIP) for axis in 'xyz'),
    optional_material_param('eps_dc_xy', 'Static relative permittivity, cross term', '1',
                            POTENTIAL_PROPERTY_ARRAYS['eps_dc_xy'], help_text='Refused unless 0. ' + _PERMITTIVITY_HELP,
                            tip='Cross term of a rotated crystal; not solved by this physics.'),
)

ELECTROSTATICS_BEM = PhysicsType(
    name=TYPE_NAME,
    label='Electrostatics, boundary elements',
    default_instance_name=INSTANCE_NAME,
    family='',
    group='electrical',
    summary='Capacitances of conductors in open space, in one insulator or with insulating bodies around them, from '
            'their surfaces only: no surrounding mesh or outer boundary needed. Planar 2D, axisymmetric (r, z) or 3D.',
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
                'charges, the capacitance matrix, the energy, the force and torque on selected bodies '
                '(force_calculation, from the charges), the surface charge density per conductor element, V and '
                'E at probes and at the dielectric element centroids. The dielectric (setting eps_r) is unbounded, '
                "and homogeneous by default: the materials are then not read; dielectrics 'materials' puts bodies of "
                "the materials' isotropic eps_dc in it by symmetric multi-region boundary elements (fem.bem_regions; "
                'dense, free charges). Model mirror planes (features symmetry, antisymmetry, or those of another '
                'physics) by image panels. The window is no boundary: conductors must be closed inside it or continue '
                'across a symmetry plane. Not here: anisotropic or graded dielectrics, dielectric layers running '
                'beyond the window (electrostatics, with its bem_exterior).',
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=_MATERIAL_PROPERTIES,
    unset_values=ELECTROSTATICS_BEM_UNSET_VALUES,
    optional_material_schema={name: (default, _PERMITTIVITY_NAMES) for name, default in PERMITTIVITY_ARRAYS.items()},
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
    scalar_outputs=with_force_scalars(_scalar_outputs),
    scalar_outputs_dimensions=True,   # force scalars: planar 2D lists force_x / _y, torque_z only
    scalar_outputs_help=_SCALAR_OUTPUTS_HELP + force_scalars_help(None),
)


def _selftest_cases():
    from .selftests_bem import BEM_SELFTEST_CASES
    from .selftests_bem_forces import BEM_FORCE_SELFTEST_CASES
    return BEM_SELFTEST_CASES + BEM_FORCE_SELFTEST_CASES


def register(registry):
    """The electrostatics_bem type, then its selftest loader."""
    registry.register_physics(ELECTROSTATICS_BEM)
    registry.register_selftests(_selftest_cases)
