"""Model features 'design_region' and 'adjoint_objective' of em_fdfd_3d on tetrahedra (3D inverse design: the
optimization study varies per-element or, z-extruded, per-column densities, fem_design3d / fem_adjoint3d give J and its
adjoint gradient): params, apply, results, validation and memory estimates; definition_fdfd3d appends
DESIGN_FEATURES."""
import math
from dataclasses import replace

from ...core.constants import TETRAHEDRON_MESH
from ...core.design_density import design_region_result
from ...core.memory_estimate import (BOOL_BYTES, COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, FLOAT64_BYTES,
                                     INT32_BYTES, INT64_BYTES, MemoryEstimate)
from ...model.definition_helpers import element_order
from ...model.schema import (FREQUENCY_DOMAIN_STUDY, OPTIMIZATION_STUDY, FeatureType, Issue, Param, feature_path,
                             resolve_values)
from ...model.varied_values import stays_equal, stays_idle
from ..em.definition_common import object_result, single_object
from ..em.definition_design import _PARAMS as _PLANAR_DESIGN_PARAMS, painted_loss_issues
from .fem_adjoint3d import (INTENSITY_COMPONENTS, OBJECTIVE_QUANTITIES_3D, FieldIntensityObjective3D,
                            PortPowerObjective3D, objective_result_3d)

DESIGN_REGION = 'design_region'
ADJOINT_OBJECTIVE = 'adjoint_objective'
EXTRUDE_AXES = ('none', 'z')
# studies with a driven solve on tetrahedra (definition_fdfd3d: the 'linear' role and the frequency_domain checks)
DRIVEN_STUDIES = (FREQUENCY_DOMAIN_STUDY, OPTIMIZATION_STUDY)
_N_LOCAL = {1: 6, 2: 20}          # Nedelec dofs per tetrahedron
_UNIQUE_SHARE = 0.5               # unique design mass entries per element-block entry (an upper figure: shared dofs)
_ROW_ENTRIES = {1: 18, 2: 45}     # stored entries per Nedelec row (definition_fdfd3d _NEDELEC_ROW_ENTRIES)

_FILTER_HELP = ('Radius R of the conic filter rho_tilde_a = sum_b w_ab V_b rho_b / sum_b w_ab V_b, w_ab = max(0, R - '
                '|c_a - c_b|) over the element centroids c (V: element volume): smallest feature ~R, no checkerboards; '
                '0 = none. Use >= 2 element sizes. Host memory 24 B per filter entry, ~ elements x 4/3 pi R^3 / '
                '(mean element volume) entries (a k-d tree finds the pairs).')
_DESIGN_PARAMS = tuple(replace(param, help=_FILTER_HELP) if param.name == 'filter_radius' else param
                       for param in _PLANAR_DESIGN_PARAMS) + (
    Param('extrude_axis', 'choice', 'none', label='Same shape along', choices=EXTRUDE_AXES,
          choice_labels=(('none', 'Nothing (free 3D material)'), ('z', 'z (one etched mask)')),
          help="'z': one density per column of a planar grid (pitch about the element size) for all elements over one "
               'another, so the design is one mask etched straight down, as a lithography step makes; each element '
               'takes the planar conic filter of the columns at its own (x, y), filter_radius is then a planar '
               "radius and the gradient sums over each column. Needed for the study's minimum_width / minimum_gap and "
               "for export_layout(design=...). 'none': one density per element.",
          tip='z gives the design the same outline at every height, which one etched mask can make; it is needed for '
              'minimum widths and for exporting the design as a mask.'),)
_DESIGN_DESCRIPTION = (
    'Density design region of em_fdfd_3d on a tetrahedra mesh: every element of the selected objects has a density '
    'rho in [0, 1], filtered (conic, over the element centroids) and projected (tanh) to rho_bar, and gets eps = '
    'eps_min + rho_bar (eps_max - eps_min) in eps_r and in eps_xx / eps_yy when allocated (isotropic), overwriting the '
    "material permittivity. Select objects ('all' is refused: it reaches the PML shell); the elements must lie inside "
    'the window (not the PML shell), outside pec_domain conductors and off every wave-port plane (no element with a '
    'face on a port: the port modes are held fixed by the gradient); a Bloch phase (bloch_k != 0) and the '
    'beam_envelope are refused (the adjoint needs a complex symmetric operator). The driven solve then refreshes only '
    "the design elements' mass blocks in the kept assembly of each design wavelength (fixed sparsity pattern, the "
    'factor refactorised in place), never re-assembling the rest. The optimization study varies rho to maximise the '
    'adjoint_objective sum J (one forward and one adjoint solve per design wavelength on the same factor); a '
    'frequency_domain study solves the initial_density design. Output field design_density = rho_bar per element (0 '
    "outside). Result 'xy' versus iteration as the 2D design_region: series objective (J in the objectives' unit: W "
    'for port power) and grayness; extras n_cells (elements), eps_min, eps_max, mean_density, final_grayness, '
    'fill_fraction (volume-weighted mean rho_bar), eta_sensitivity, note. extrude_axis z: one density per column along '
    "z (extra n_variables) and the design's mask as extra layout (planar cells and their filtered densities).")
_DESIGN_SUMMARY = ('Marks the elements whose material a 3D optimization study may change one by one, between two '
                   "permittivities, to improve the 'Optimization objective' features.")

_COMPONENT_LABELS = (('all', '|E|^2 (all components)'), ('x', '|Ex|^2'), ('y', '|Ey|^2'), ('z', '|Ez|^2'))
_PORT_POWER = (('quantity', ('port_power',)),)
_INTENSITY = (('quantity', ('field_intensity',)),)
_OBJECTIVE_PARAMS = (
    Param('quantity', 'choice', 'port_power', label='Quantity', choices=OBJECTIVE_QUANTITIES_3D,
          choice_labels=(('port_power', 'Mode power out of a wave port'),
                         ('field_intensity', 'Field intensity at a point')),
          help='port_power = |b|^2 [W]: outgoing power wave of mode mode_number of the wave_port feature named port, '
               'in the drive column (1 W incident per port excitation; its reference shift included); field_intensity '
               '= |E|^2 [V^2/m^2] (or one component) at the selected point.',
          tip='What this objective measures: the power leaving through one mode of a wave port, or the field '
              'strength at a point.'),
    Param('port', 'str', '', label='Wave port', visible_if=_PORT_POWER,
          help='Name of the wave_port feature of this physics whose outgoing mode power is measured.',
          tip='Name of the wave port feature whose output power is the goal.'),
    Param('mode_number', 'int', 1, label='Mode number', min=1, visible_if=_PORT_POWER,
          help="Mode of the port (1-based, the port's mode order, tracked across wavelengths).",
          tip='Which mode of the port: 1 = the first (fundamental) mode.'),
    Param('component', 'choice', 'all', label='Component', choices=INTENSITY_COMPONENTS,
          choice_labels=_COMPONENT_LABELS, visible_if=_INTENSITY,
          help='all: |Ex|^2 + |Ey|^2 + |Ez|^2; x / y / z: that component only (the Nedelec field of the element '
               'holding the point).',
          tip='Measure the whole field strength or one component.'),
    Param('drive', 'str', '', label='Driving column',
          help="Driven column the quantity is read from: '' = the first column (every volume source summed, else the "
               "first port excitation), 'sources', or a port excitation label (the wave_port name; name:k for mode "
               'k of a multi-mode port).',
          tip='Which excitation drives the measured field: empty for the sources (or the first port), or a port '
              'name.'),
    Param('weight', 'float', 1.0, label='Weight', unit='1',
          help='Factor in J = sum over the enabled objectives and their wavelengths of weight x quantity: 1 '
               'maximises the quantity, -1 minimises it, 0 only records it.',
          tip='How much this measurement counts: 1 to increase it, -1 to decrease it, 0 to only record it.'),
    Param('wavelengths', 'float_list', None, label='Design wavelengths', unit='m', min=0.0, min_exclusive=True,
          optional=True,
          help='Vacuum wavelengths [m] at which the optimization study evaluates this objective (each adds one '
               'forward and one adjoint solve per evaluation, and keeps one assembly); empty = the physics '
               'wavelength setting. A frequency_domain study records it at its own wavelengths.',
          tip='Wavelengths at which this goal counts in an optimization (broadband design); empty uses the physics '
              'wavelength.'),
)
_OBJECTIVE_DESCRIPTION = (
    'Objective term of the 3D inverse design (em_fdfd_3d on tetrahedra): port_power (|b|^2 of a wave-port mode, W) '
    'or field_intensity (|E|^2 at the selected point, V^2/m^2) times weight, summed over its design wavelengths. The '
    'optimization study maximises J = the sum over every enabled objective; its gradient dJ/d eps per design element '
    'comes from one adjoint solve per design wavelength on the forward factor (the complex symmetric system: '
    'reciprocal media, no Bloch phase, no beam envelope), shown as output field eps_sensitivity (dJ/d eps_r per '
    'element volume). Port modes, sources, sigma_e, poles and mu_r are held fixed. A frequency_domain study records '
    "the quantity at every solved wavelength (no gradient). Result 'xy' versus vacuum wavelength: series value and "
    'weighted (weight x value); extras frequency, wavelength, quantity, weight, unit.')
_OBJECTIVE_SUMMARY = ('Marks a goal for a 3D optimization: the power leaving through a port mode or the field '
                      'strength at a point.')


# ---- shared ----
def _study_issues(vctx, path, feature_type):
    if vctx.study_type in DRIVEN_STUDIES:
        return []
    return [Issue('warning', path, f'{feature_type} acts only in a {FREQUENCY_DOMAIN_STUDY} or {OPTIMIZATION_STUDY} '
                                   f'study (driven solve); the {vctx.study_type} study ignores it')]


def _element_order(context) -> int:
    """Nedelec degree of the physics (2 when its settings do not resolve: the larger figure)."""
    try:
        settings = resolve_values(context.registry.physics_type(context.physics_spec.type).settings,
                                  context.physics_spec.settings or {}, context.parameters)
    except (ValueError, KeyError, TypeError):   # reported by the physics' validate
        return 2
    return element_order(settings)


def _nedelec_rows(mesh, order) -> int:
    """Nedelec unknowns of a TetrahedronMeshEstimate (definition_fdfd3d.nedelec_unknowns: an upper figure)."""
    return int(mesh.n_edges) if order == 1 else 2 * int(mesh.n_edges + mesh.n_faces)


def design_wavelength_count(physics_spec, parameters) -> int:
    """Distinct design wavelengths of the enabled adjoint_objective features of a physics (an empty list counts the
    wavelength setting once), at least 1."""
    wavelengths, default = set(), False
    for feature in physics_spec.features:
        if not feature.enabled or feature.type != ADJOINT_OBJECTIVE:
            continue
        try:
            values = resolve_values(_OBJECTIVE_PARAMS, feature.params or {}, parameters)
        except (ValueError, KeyError, TypeError):   # reported by the feature's validate
            continue
        if values['wavelengths']:
            wavelengths.update(float(value) for value in values['wavelengths'])
        else:
            default = True
    return max(1, len(wavelengths) + int(default))


def has_design(physics_spec) -> bool:
    """True with an enabled design_region on the physics."""
    return any(feature.enabled and feature.type == DESIGN_REGION for feature in physics_spec.features)


# ---- design region ----
def _validate_design_region(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = _study_issues(vctx, path, DESIGN_REGION)
    if 'all' in feature_spec.selection:
        issues.append(Issue('error', path, "design_region selects 'all' (the PML shell too): select the design "
                                           'objects'))
    if vctx.study_type == FREQUENCY_DOMAIN_STUDY:
        issues.append(Issue('info', path, f'design_region keeps its initial_density design in a {vctx.study_type} '
                                          f'study; only an {OPTIMIZATION_STUDY} study changes it'))
    if (values.get('eps_min') == values.get('eps_max')
            and stays_equal(vctx, feature_spec.params, ('eps_min', 'eps_max'))):
        issues.append(Issue('warning', path, f"eps_min equals eps_max ({values.get('eps_min')!r}): the density does "
                                             'not change the permittivity, so there is nothing to optimise'))
    return issues + painted_loss_issues(vctx, physics_spec, feature_spec, values, follows=False)


def _apply_design_region(ctx, solver, feature_spec, values, selection):
    if selection.is_all:   # refused by _validate_design_region
        raise ValueError(f"design_region '{feature_spec.name}' selects 'all': select the design objects")
    return solver.add_design_region(ctx.domain_mask(selection.entities), values['eps_min'], values['eps_max'],
                                    initial_density=values['initial_density'], filter_radius=values['filter_radius'],
                                    projection_beta=values['projection_beta'],
                                    projection_eta=values['projection_eta'],
                                    extruded=values['extrude_axis'] == 'z')


def _design_memory_estimate(values, n_selected_cells, mesh, context):
    """Host: the unit mass blocks M0 (float64 n_local^2 per design element; recomputed per chunk past
    fem_design3d.DESIGN_BLOCK_CACHE_BYTES, booked anyway: an upper figure), the slot map (int32 per block entry, int64
    per unique entry), per design wavelength the base values (complex128 per unique entry) and the material snapshot
    (4 complex128 + 1 bool per element), the kept K and M CSR of every design wavelength beyond the first, the filter
    entries (24 B each, ~ elements x 4/3 pi R^3 / mean volume, z-extruded pi R^2 / (6 mean volumes)^(2/3), capped at
    the design elements) and the density vectors."""
    if mesh is None or mesh.kind != TETRAHEDRON_MESH:
        return MemoryEstimate.from_items()
    order = _element_order(context)
    n_local = _N_LOCAL[order]
    design = max(int(n_selected_cells), 1)
    n_elements = int(mesh.n_elements)
    entries = design * n_local * n_local
    unique = int(_UNIQUE_SHARE * entries)
    wavelengths = design_wavelength_count(context.physics_spec, context.parameters)
    volume = math.prod(float(mesh.extent[2 * axis + 1] - mesh.extent[2 * axis]) for axis in range(3))
    mean_volume = volume / max(n_elements, 1)
    radius = float(values['filter_radius'])
    if values['extrude_axis'] == 'z':   # the columns within R: core.design_density.column_edges pitch
        reached = math.pi * radius ** 2 / (6.0 * mean_volume) ** (2.0 / 3.0)
    else:
        reached = (4.0 / 3.0) * math.pi * radius ** 3 / mean_volume
    neighbours = min(float(design), 1.0 + reached)
    rows = _nedelec_rows(mesh, order)
    matrix_bytes = 2 * _ROW_ENTRIES[order] * COMPLEX128_CSR_ENTRY_BYTES * rows   # K and M of one more wavelength
    items = (
        (f'design unit mass blocks M0 (float64 {n_local} x {n_local} per design element)', FLOAT64_BYTES * entries),
        ('design slot map (int32 per block entry, int64 per unique entry)',
         INT32_BYTES * entries + INT64_BYTES * unique),
        (f'design base values and material snapshots ({wavelengths} design wavelength(s))',
         wavelengths * (COMPLEX128_BYTES * unique + (4 * COMPLEX128_BYTES + BOOL_BYTES) * n_elements)),
        (f'kept driven K and M of {wavelengths - 1} further design wavelength(s)', (wavelengths - 1) * matrix_bytes),
        (f'design filter entries (~{neighbours:.3g} per element, 24 B each)', int(24 * design * neighbours)),
        ('design densities and chain-rule vectors (6 x float64 per design element)', 6 * FLOAT64_BYTES * design),
    )
    return MemoryEstimate.from_items(host_items=items)


# ---- adjoint objective ----
def _wave_port_modes(physics_spec, parameters) -> dict:
    """{wave_port feature name: n_modes} of the enabled wave ports of the physics (unresolved ones: 1)."""
    from .definition_fem_ports3d import _PARAMS as _PORT_PARAMS
    from .definition_fem_ports3d import WAVE_PORT
    ports = {}
    for feature in physics_spec.features:
        if feature.enabled and feature.type == WAVE_PORT:
            try:
                ports[feature.name] = int(resolve_values(_PORT_PARAMS, feature.params or {}, parameters)['n_modes'])
            except (ValueError, KeyError, TypeError):
                ports[feature.name] = 1
    return ports


def _validate_objective(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = _study_issues(vctx, path, ADJOINT_OBJECTIVE)
    points = list(vctx.objects(feature_spec.selection))
    if values['quantity'] == 'port_power':
        ports = _wave_port_modes(physics_spec, vctx.parameters)
        if values['port'] not in ports:
            issues.append(Issue('error', path, f"port {values['port']!r} is not an enabled wave_port feature of "
                                               f"'{physics_spec.name}' (wave ports: {', '.join(ports) or 'none'})"))
        elif int(values['mode_number']) > ports[values['port']]:
            issues.append(Issue('error', path, f"mode_number {values['mode_number']} exceeds the "
                                               f"{ports[values['port']]} modes of wave port {values['port']!r}"))
        if points:
            issues.append(Issue('warning', path, 'port_power ignores the selected point'))
    elif len(points) != 1:
        issues.append(Issue('error', path, 'field_intensity needs exactly one selected point object'))
    if vctx.study_type == OPTIMIZATION_STUDY and not has_design(physics_spec):
        issues.append(Issue('error', path, f"no enabled design_region on '{physics_spec.name}': the objective has no "
                                           'design to change (add a design_region to this physics or disable it)'))
    if values['weight'] == 0.0 and stays_idle(vctx, feature_spec.params, ('weight',)):
        issues.append(Issue('info', path, 'weight 0: the objective is only recorded'))
    return issues


def _apply_objective(ctx, solver, feature_spec, values, selection):
    common = {'drive': values['drive'], 'weight': values['weight'], 'wavelengths': values['wavelengths'] or None}
    if values['quantity'] == 'port_power':
        objective = PortPowerObjective3D(feature_spec.name, values['port'], mode_number=int(values['mode_number']),
                                         **common)
    else:
        point = ctx.point_position(single_object(selection, feature_spec, 'point'))
        objective = FieldIntensityObjective3D(feature_spec.name, point, component=values['component'], **common)
    return solver.add_objective(objective)


def _objective_memory_estimate(values, n_selected_cells, mesh, context):
    """Host (the driven solve and its adjoint run on the host): the adjoint block of one column (full-numbering
    cotangents, the free right-hand side, the free and expanded solutions: 4 complex128 per Nedelec unknown) and the
    per-element gradient (float64 + float32 per element); booked per objective feature although the objectives of a
    physics share one block (an upper figure)."""
    if mesh is None or mesh.kind != TETRAHEDRON_MESH:
        return MemoryEstimate.from_items()
    rows = _nedelec_rows(mesh, _element_order(context))
    return MemoryEstimate.from_items(host_items=(
        ('adjoint solve vectors (4 x complex128 per Nedelec unknown and column)', 4 * COMPLEX128_BYTES * rows),
        ('adjoint gradient per element (float64 + float32)', 12 * int(mesh.n_elements))))


DESIGN_FEATURES = (
    FeatureType(DESIGN_REGION, 'Design region', 'domain_condition', 'domain', params=_DESIGN_PARAMS,
                writes_materials=True, result_kind='xy', description=_DESIGN_DESCRIPTION, summary=_DESIGN_SUMMARY,
                apply=_apply_design_region, result=object_result(design_region_result),
                validate=_validate_design_region, memory_estimate=_design_memory_estimate,
                memory_estimate_context=True, grids=(TETRAHEDRON_MESH,)),
    FeatureType(ADJOINT_OBJECTIVE, 'Optimization objective', 'monitor', 'point', params=_OBJECTIVE_PARAMS,
                object_kinds=('point',), min_entities=0, max_entities=1, result_kind='xy',
                description=_OBJECTIVE_DESCRIPTION, summary=_OBJECTIVE_SUMMARY, apply=_apply_objective,
                result=object_result(objective_result_3d), validate=_validate_objective,
                memory_estimate=_objective_memory_estimate, memory_estimate_context=True,
                grids=(TETRAHEDRON_MESH,)),
)
