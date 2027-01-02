"""Model-layer definition of the 'thermoviscous_acoustics' physics type (the linearised Navier-Stokes, continuity and
energy equations of a fluid in the frequency domain on triangle meshes, planar or axisymmetric: settings, wall / port /
probe features, validation, estimates) and its selftest loader; registered by physics/acoustics/definition.register
(after pressure_acoustics_bem)."""
import cmath
import math

from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.constants import FREE_MESH_KINDS, TRIANGLE_MESH
from ...core.harmonic_probe import SERIES_PARTS, harmonic_probe_result, series_name
from ...core.memory_estimate import (COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, FLOAT32_BYTES, FLOAT64_BYTES,
                                     MemoryEstimate, solver_item, superlu_host_bytes)
from ...fem.diffusion import FEM_FILL_FACTOR, lagrange_entries_per_dof
from ...model.definition_helpers import (AXISYMMETRIC, AXISYMMETRIC_SPACE_SETTINGS, MAGNETIC_AC_DIRECT_BACK_ENDS,
                                         axisymmetric_issues, cudss_external, frequency_response_values,
                                         frequency_sweep_counts, geometry_param, harmonic_frequency_items,
                                         is_axisymmetric, mirror_feature_issues, numpy_calls, plain_number,
                                         reports_model_checks, resolved_back_end, selected_material_data,
                                         study_frequency_band, validate_points_inside, face_conflicts, held_face_issues)
from ...model.schema import FREQUENCY_RESPONSE_STUDY, FeatureType, Issue, Param, PhysicsType, SolverRole, feature_path
from ...solvers.direct_estimates import joined_entries, mesh_factor_entries
from ...solvers.sparse_direct import CUDSS_BACK_ENDS, scipy_available
from .definition_harmonic import _BULK_VISCOSITY_PARAM, _FLUID_PARAMS, _MATERIAL_PROPERTIES
from .solver_thermoviscous import (DEFAULT_TEMPERATURE, FIELD_INFOS, PROBE_UNITS, STATE_NAMES, THERMOVISCOUS_SCHEMA)

TYPE_NAME = 'thermoviscous_acoustics'   # = selftests_thermoviscous_full.TYPE_NAME (selftests never import this)
INSTANCE_NAME = 'thermoviscous_acoustics'
_GRIDS = (TRIANGLE_MESH,)
_WALL_FEATURES = ('wall', 'slip_wall', 'velocity')
_DRIVE_FEATURES = ('velocity', 'pressure')
_THERMAL = 'thermal'
# unknowns per scalar P2 dof (v_x, v_y, T; + the P1 pressure on the nodes) and stored entries of the pencil per scalar
# P2 operator entry (the 3 x 3 v / T blocks, the v-p and p-T couplings: a bound)
_UNKNOWNS_PER_DOF = 3
_ENTRIES_PER_ENTRY = 9
_HOST_CSR_COPIES = 6        # S0, S1, B rows, their aligned copies on the summed pattern and one frequency's values
_HOST_VECTORS_PER_UNKNOWN = 8   # fixed, load, solution, rhs, products, display copies (complex128)
_LOCAL_BLOCK = 2 * 6 + 3 + 6    # unknowns per element (P2 v, P1 p, P2 T): the assembly COO blocks
# the linear role: complex symmetric LDL^T of an indefinite saddle point (pressure rows): double precision only, cuDSS
# 'auto' on the gpu backend (no mixed back end: the float32 factor of the saddle point is not trusted)
THERMOVISCOUS_LINEAR_ROLE = SolverRole('general', 'sparse_direct', precisions=('double',),
                                       setting_choices={'back_end': MAGNETIC_AC_DIRECT_BACK_ENDS},
                                       auto_back_ends={TRIANGLE_MESH: 'cudss'})

_GEOMETRY_PARAM = geometry_param(
    'a fluid uniform along z (slits, channels); probes per metre of depth',
    'whole rings (tubes, pores); v_r = 0 is held on the axis, no feature may select x_lo',
    'a slit or channel cross-section.',
    'A tube or pore: the drawing is its half cross-section.',
    axis_text='v_r = 0 is held there; a feature there is refused')
_SETTINGS = (_GEOMETRY_PARAM, *_FLUID_PARAMS, _BULK_VISCOSITY_PARAM,
             Param('equilibrium_temperature', 'float', DEFAULT_TEMPERATURE, label='Equilibrium temperature', unit='K',
                   min=0.0, min_exclusive=True,
                   help='T0 of the fluid at rest: the thermal coupling a = sqrt((gamma - 1) c_p / T0) / c (an ideal '
                        'gas: a = 1 / T0) and the scale of the temperature field T [K].',
                   tip='Absolute temperature of the fluid at rest; 293.15 K is 20 C.'))

_THERMAL_CHOICES = ('isothermal', 'adiabatic')


def _thermal_param(default):
    return Param(_THERMAL, 'choice', default, label='Thermal condition', choices=_THERMAL_CHOICES,
                 choice_labels=(('isothermal', 'Isothermal (T = 0)'), ('adiabatic', 'Adiabatic (no heat flux)')),
                 help='isothermal: the acoustic temperature vanishes (a solid wall of high heat capacity); adiabatic: '
                      'no heat flux. Isothermal needs the thermal coupling (heat_capacity_ratio > 1 and '
                      'thermal_conductivity > 0).',
                 tip='Whether the wall keeps the fluid at its own temperature or lets no heat through.')


_PHASE_PARAM = Param('phase', 'float', 0.0, label='Phase', unit='deg', help='Phase of the drive (exp(+j omega t)).',
                     tip='Phase shift of this drive in degrees.')
_WALL_PARAMS = (_thermal_param('isothermal'),)
_SLIP_PARAMS = (_thermal_param('adiabatic'),)
_VELOCITY_PARAMS = (
    Param('v_x', 'float', 0.0, label='Velocity x', unit='m/s', help='x (axisymmetric: r) velocity of the wall.',
          tip='Wall velocity along x.'),
    Param('v_y', 'float', 0.0, label='Velocity y', unit='m/s', help='y (axisymmetric: z) velocity of the wall.',
          tip='Wall velocity along y.'),
    _PHASE_PARAM, _thermal_param('isothermal'))
_PRESSURE_PARAMS = (
    Param('pressure', 'float', 1.0, label='Pressure amplitude', unit='Pa',
          help='p0 of the normal traction sigma n = -p0 n on the port (the pressure where the viscous normal stress is '
               'small).', tip='Pressure applied on the port.'),
    _PHASE_PARAM)


# ---- apply / result callbacks (worker thread) ----
def _targets(ctx, selection) -> list:
    """Outer face names and the object outline edges (int64) of a boundary selection."""
    targets = list(selection.outer_faces)
    if selection.objects:
        edges = to_host(ctx.boundary_edges(selection.objects))
        if len(edges):
            targets.append(edges)
    return targets


def _rotation(values):
    return cmath.exp(1j * math.radians(values['phase']))


def _make_wall_apply(mechanical):
    def apply(ctx, solver, feature_spec, values, selection):
        velocity = None
        if 'v_x' in values:
            velocity = (values['v_x'] * _rotation(values), values['v_y'] * _rotation(values))
        for target in _targets(ctx, selection):
            solver.add_wall(target, mechanical, values[_THERMAL] if _THERMAL in values else 'adiabatic', velocity)
        return None
    return apply


def _apply_port(ctx, solver, feature_spec, values, selection):
    for target in _targets(ctx, selection):
        solver.add_port(target, values['pressure'] * _rotation(values))
    return None


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"feature '{feature_spec.name}' needs exactly one point object, got {len(selection.objects)}")
    return solver.add_frequency_probe(ctx.point(selection.objects[0]), label=f'Probe {feature_spec.name}')


def _probe_result(session, solver, record, feature_spec, options):
    """harmonic_probe_result with each component's own unit (p Pa, v m/s, T K; phases rad)."""
    result = harmonic_probe_result(record)
    for component, unit in PROBE_UNITS.items():
        for part in SERIES_PARTS:
            result['series_units'][series_name(component, part)] = 'rad' if part == 'phase' else unit
    result['unit'] = ', '.join(f'{component} {unit}' for component, unit in PROBE_UNITS.items())
    return result


def _create(ctx, physics_spec, values):
    """ThermoviscousAcousticsPhysics with the 'linear' sparse_direct runtime and the fluid settings."""
    from .solver_thermoviscous import ThermoviscousAcousticsPhysics   # lazy: solver code at create only
    return ThermoviscousAcousticsPhysics(
        ctx.domain, ctx.solvers(physics_spec.name).get('linear'), viscosity=values['dynamic_viscosity'],
        bulk_viscosity=values['bulk_viscosity'], conductivity=values['thermal_conductivity'],
        heat_capacity=values['heat_capacity'], gamma=values['heat_capacity_ratio'],
        temperature=values['equilibrium_temperature'], axisymmetric=is_axisymmetric(values))


# ---- validation (CPU only) ----
def _thermal_coupling(settings_values) -> bool:
    return settings_values['heat_capacity_ratio'] > 1.0 and settings_values['thermal_conductivity'] > 0.0


def _material_issues(vctx, physics_spec, path):
    """Once per model: no selected material with rho and sound_speed > 0 (error)."""
    if not reports_model_checks(vctx, physics_spec, TYPE_NAME):
        return []
    for _, properties, _ in selected_material_data(vctx.spec, unresolved=True):
        if properties is None:   # reported at the material
            return []
        rho, speed = (plain_number(properties.get(name), vctx.parameters) for name in ('rho', 'sound_speed'))
        if properties.get('rho') is not None and properties.get('sound_speed') is not None and (
                rho is None or rho > 0.0) and (speed is None or speed > 0.0):
            return []
    return [Issue('error', path, 'no selected material sets both a density (rho) and a sound speed (sound_speed) > 0: '
                                 'every window element is fluid (air: 1.2 kg/m^3, 343 m/s)')]


def _resolution_issues(vctx, settings_values, path, band):
    """Warning when the smallest element is larger than the thinner of the viscous and thermal boundary layers
    delta_v = sqrt(2 mu / (omega rho)), delta_t = sqrt(2 kappa / (omega rho c_p)) at the highest study frequency (the
    densest plain material rho)."""
    mesh = vctx.mesh
    if mesh is None or band is None or not band[1] > 0.0:
        return []
    densest = None
    for _, properties, _ in selected_material_data(vctx.spec):
        rho = plain_number(properties.get('rho'), vctx.parameters)
        if rho and rho > 0.0:
            densest = rho if densest is None else max(densest, rho)
    if densest is None:
        return []
    omega = 2.0 * math.pi * band[1]
    viscous = math.sqrt(2.0 * settings_values['dynamic_viscosity'] / (omega * densest))
    layers = [viscous]
    if _thermal_coupling(settings_values):
        layers.append(math.sqrt(2.0 * settings_values['thermal_conductivity']
                                / (omega * densest * settings_values['heat_capacity'])))
    layer = min(layers)
    size = float(getattr(mesh, 'dx_min', 0.0) or 0.0)
    if not size > layer:
        return []
    return [Issue('warning', path, f'the smallest element ({size:.4g} m) is larger than the boundary layer '
                                   f'({layer:.4g} m at {band[1]:.6g} Hz): the wall losses are under-resolved; refine '
                                   'strips along the walls (mesh refinements) and set an explicit h_min below the '
                                   'layer thickness')]


def _validate(vctx, physics_spec, settings_values):
    """scipy, materials, a drive, the axis, the boundary-layer resolution."""
    path = ('physics', physics_spec.name)
    if not settings_values:
        return []
    issues = []
    if not scipy_available():
        issues.append(Issue('error', path, 'thermoviscous_acoustics assembles and factorises with scipy, which is not '
                                           'installed: pip install scipy'))
    enabled = [feature.type for feature in physics_spec.features if feature.enabled]
    if not any(kind in _DRIVE_FEATURES for kind in enabled):
        issues.append(Issue('warning', path, 'nothing drives the field: add a pressure port or a velocity wall'))
    issues.extend(face_conflicts(vctx, physics_spec, ('wall', 'slip_wall', 'velocity', 'symmetry'), path,
                                 holds=lambda feature: True))
    issues.extend(held_face_issues(vctx, physics_spec, ('wall', 'slip_wall', 'velocity', 'symmetry'), ('pressure',),
                                   'the velocity'))
    issues.extend(_material_issues(vctx, physics_spec, path))
    band = study_frequency_band(vctx.spec, vctx.registry, vctx.parameters)
    issues.extend(_resolution_issues(vctx, settings_values, path, band))
    if is_axisymmetric(settings_values) and not vctx.spec.is_3d:
        issues.extend(axisymmetric_issues(vctx, physics_spec, path, TYPE_NAME, axis_severity='error',
                                          axis_consequence='v_r = 0 is held there by construction: remove x_lo '
                                                           'from the selection'))
    study = frequency_response_values(vctx.spec, vctx.registry, vctx.parameters) or {}
    if study.get('sweep_method', 'direct') != 'direct':
        issues.append(Issue('error', path, f"sweep_method '{study['sweep_method']}': thermoviscous_acoustics solves "
                                           "each frequency directly (sweep_method 'direct')"))
    return issues


def _validate_thermal(vctx, physics_spec, feature_spec, values):
    """An isothermal condition needs the temperature field (heat_capacity_ratio > 1 and thermal_conductivity > 0)."""
    if not values or values.get(_THERMAL) != 'isothermal':
        return []
    settings_values = vctx.values(_SETTINGS, physics_spec.settings)
    if not settings_values or _thermal_coupling(settings_values):
        return []
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  'isothermal needs the temperature field, which heat_capacity_ratio 1 or thermal_conductivity 0 '
                  'drops: set the thermal condition adiabatic')]


def _validate_symmetry(vctx, physics_spec, feature_spec, values):
    """symmetry: the shared mirror-feature rules (definition_helpers.mirror_feature_issues)."""
    return mirror_feature_issues(vctx, physics_spec, feature_spec, _SETTINGS)


# ---- estimates ----
def _size(mesh) -> tuple:
    """(unknowns, stored pencil entries) bound: 3 per scalar P2 dof + the nodal pressure, 9 x the P2 operator
    entries."""
    dofs = int(mesh.n_nodes) + int(mesh.n_edges)
    unknowns = _UNKNOWNS_PER_DOF * dofs + int(mesh.n_nodes)
    return unknowns, int(round(_ENTRIES_PER_ENTRY * lagrange_entries_per_dof(mesh, 2) * dofs))


def _memory_estimate(settings_values, mesh, context):
    """Bounded (the whole mesh fluid, thermal coupling on): per-element state; host S0 / S1 / B CSRs, their aligned
    copies and a frequency's values, the complex vectors and the assembly COO; the 'linear' factor (host SuperLU,
    counted fill, or the cuDSS factor outside the pool). Uncalibrated."""
    if mesh.kind not in _GRIDS:
        return MemoryEstimate()
    unknowns, entries = _size(mesh)
    elements = int(mesh.n_elements)
    cudss = resolved_back_end(context.solvers) in CUDSS_BACK_ENDS
    factors = (((solver_item('linear', 'cuDSS factor of S0 + j omega S1'), unknowns, entries, COMPLEX128_BYTES, 2,
                 False),) if cudss else ())
    host_items = [('pencil CSRs (S0, S1, B rows, aligned copies, frequency values)',
                   _HOST_CSR_COPIES * COMPLEX128_CSR_ENTRY_BYTES * entries),
                  ('complex vectors (held values, loads, solutions, display)',
                   _HOST_VECTORS_PER_UNKNOWN * COMPLEX128_BYTES * unknowns),
                  ('assembly COO (transient)', 3 * FLOAT64_BYTES * _LOCAL_BLOCK * _LOCAL_BLOCK * elements)]
    if not cudss:
        nodes = int(mesh.n_nodes)
        fill = joined_entries(mesh_factor_entries(mesh, 2, unknowns - nodes, _UNKNOWNS_PER_DOF),
                              mesh_factor_entries(mesh, 1, nodes))
        host_items.insert(0, (solver_item('linear', 'complex factor (SuperLU, counted fill)'),
                              superlu_host_bytes(fill, unknowns, entries)))
    return MemoryEstimate.from_items(
        ((f'element state ({len(STATE_NAMES)} x float32)', len(STATE_NAMES) * FLOAT32_BYTES * elements),),
        host_items=tuple(host_items), **cudss_external(factors))


def _time_estimate(settings_values, mesh, context):
    """One complex factorisation and solve of the 'linear' role per frequency (bounded size, FEM fill) and the host
    bookkeeping around it (harmonic_frequency_items); the assembly is not estimated."""
    if mesh.kind not in _GRIDS:
        return te.TimeEstimate(not_estimated=('thermoviscous_acoustics on a rectangular-cell or tetrahedron mesh',))
    unknowns, entries = _size(mesh)
    sweep = frequency_sweep_counts(context)
    cudss = resolved_back_end(context.solvers) in CUDSS_BACK_ENDS
    linear = context.solver_work('linear', unknowns=float(unknowns), nnz=float(entries), value_bytes=COMPLEX128_BYTES,
                                 rhs=1.0, dimensions=2, solves=sweep['solves'], solves_kind=sweep['solves_kind'],
                                 factorizations=sweep['factorizations'],
                                 factorizations_kind=sweep['factorizations_kind'], factor_scale=FEM_FILL_FACTOR,
                                 solve_scale=FEM_FILL_FACTOR,
                                 **({'device_values': True} if cudss else {'backend': 'cpu'}))
    host = harmonic_frequency_items(unknowns, entries, sweep, device_pencil=cudss,
                                    term_value_bytes=(FLOAT64_BYTES, FLOAT64_BYTES), frequency_terms=True)
    probes = sum(feature.enabled and feature.type == 'frequency_probe'
                 for feature in getattr(getattr(context, 'physics_spec', None), 'features', ()))
    items = (*host, te.TimeItem('probe records and shown fields', 'solve', sweep['solves'], sweep['solves_kind'],
                                (numpy_calls(20 + 10 * probes),)))
    return te.combine((te.TimeEstimate(items, not_estimated=('thermoviscous_acoustics assembly',)), linear))


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    if mesh_kind == TRIANGLE_MESH:
        return ('Taylor-Hood finite elements (quadratic velocity and temperature, linear pressure), solved directly '
                'per frequency; refine the mesh in strips along the walls to resolve the boundary layers.', [])
    if mesh_kind in FREE_MESH_KINDS:
        return 'Needs a triangle mesh (2D).', ['tetrahedron meshes are not supported']
    return 'Needs a triangle mesh (2D).', ['rectangular-cell meshes are not supported']


_EDGE_TEXT = ('On outer faces it acts on their window edge, on objects on their outlines (every edge must touch the '
              'fluid). Held velocity components accumulate over the features (the later value wins); pressure ports '
              'apply first, so walls win the corners they share with a port.')
_ALIGNED_TEXT = 'Its edges must be straight and axis-aligned (oblique or curved edges are refused at the build).'
_FEATURES = (
    FeatureType('wall', 'Wall', 'boundary_condition', 'boundary', params=_WALL_PARAMS,
                apply=_make_wall_apply('no_slip'), validate=_validate_thermal, grids=_GRIDS,
                summary='A solid wall: the fluid sticks to it (no slip), and it is isothermal or adiabatic.',
                description=f'v = 0; thermal isothermal T = 0 (default) or adiabatic dT/dn = 0. {_EDGE_TEXT} An '
                            'edge without any feature is traction free and adiabatic (an open, pressure-free '
                            'boundary).'),
    FeatureType('slip_wall', 'Slip wall', 'boundary_condition', 'boundary', params=_SLIP_PARAMS,
                apply=_make_wall_apply('slip'), validate=_validate_thermal, grids=_GRIDS,
                summary='A wall the fluid slides along without friction (no viscous boundary layer).',
                description=f'v . n = 0, tangential traction free; thermal adiabatic (default) or isothermal. '
                            f'{_ALIGNED_TEXT} {_EDGE_TEXT}'),
    FeatureType('velocity', 'Moving wall', 'boundary_condition', 'boundary', params=_VELOCITY_PARAMS,
                apply=_make_wall_apply('no_slip'), validate=_validate_thermal, grids=_GRIDS,
                summary='A wall moving with a given velocity (a piston, a vibrating membrane): it drives the field.',
                description=f'v = (v_x, v_y) exp(j phase) (no slip); thermal isothermal (default) or adiabatic. '
                            f'{_EDGE_TEXT}'),
    FeatureType('pressure', 'Pressure port', 'boundary_condition', 'boundary', params=_PRESSURE_PARAMS,
                apply=_apply_port, grids=_GRIDS,
                summary='An opening where a sound pressure is applied: it drives the field.',
                description='Normal traction sigma n = -p0 exp(j phase) n (sigma = -p I + tau), the tangential '
                            'velocity held 0, adiabatic. The pressure itself is not held (it is the P1 multiplier of '
                            f'the continuity row). {_ALIGNED_TEXT} {_EDGE_TEXT}'),
    FeatureType('symmetry', 'Symmetry', 'boundary_condition', 'boundary', allow_interior=False,
                apply=_make_wall_apply('slip'), validate=_validate_symmetry, grids=_GRIDS,
                summary='Makes the selected outer faces mirror planes, so only half of a symmetric structure needs to '
                        'be drawn.',
                description='Even mirror plane: v . n = 0, tangential traction free, adiabatic (a slip wall); fields '
                            'unfold p and T even, the normal velocity odd (core.mirror). Not on the x_lo axis or the '
                            f'x_hi cylinder of geometry axisymmetric. {_ALIGNED_TEXT}'),
    FeatureType('frequency_probe', 'Probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                result_kind='xy', apply=_apply_probe, result=_probe_result, validate=validate_points_inside,
                grids=_GRIDS,
                summary='Records the complex pressure, velocity and temperature at a point at every frequency.',
                description='Series p_*, v_x_*, v_y_*, T_* (re, im, abs, phase) vs frequency [Hz]: p [Pa] (P1), v '
                            '[m/s] and T [K] (P2) at the point; the point must lie in the fluid.'),
)

THERMOVISCOUS_ACOUSTICS = PhysicsType(
    name=TYPE_NAME,
    label='Thermoviscous Acoustics, frequency domain',
    default_instance_name=INSTANCE_NAME,
    family='',
    group='structural',
    spaces_2d=('planar', AXISYMMETRIC),
    space_settings=AXISYMMETRIC_SPACE_SETTINGS,
    summary='Sound in narrow channels, slits and small tubes where viscosity and heat conduction at the walls matter: '
            'velocity, pressure and temperature solved together. Planar or rotationally symmetric 2D.',
    description='Linearised Navier-Stokes, continuity and energy equations of a fluid at rest (exp(+j omega t), peak '
                'amplitudes; fem.thermoviscous module header): j omega rho v = -grad p + div tau, j omega (beta p - a '
                'T) + div v = 0, j omega rho c_p T - kappa lap T = j omega a T0 p, beta = gamma / (rho c^2), a = '
                'sqrt((gamma - 1) c_p / T0) / c; rho and c the material rho and sound_speed (every window element is '
                'fluid), the other constants settings. Taylor-Hood elements (P2 v and T, P1 p) on triangles, planar or '
                'axisymmetric; each frequency is one complex symmetric factorisation of S0 + j omega S1 by the linear '
                "role (back_end 'auto': cudss on the gpu backend with nvmath-python, pardiso on the cpu backend with "
                "pydiso from 1e5 unknowns, else host SuperLU), sweep_method 'direct' only. "
                'Without thermal coupling (heat_capacity_ratio 1 or thermal_conductivity 0) T is dropped. Walls (no '
                'slip / slip, isothermal / adiabatic), moving walls, pressure ports and symmetry planes; complex '
                'probes of p, v_x, v_y and T. The boundary layers (delta_v = sqrt(2 mu / (omega rho))) must be '
                'resolved by the mesh: refine strips along the walls.',
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=_MATERIAL_PROPERTIES,
    material_schema=dict(THERMOVISCOUS_SCHEMA),
    state_fields=tuple(FIELD_INFOS[name] for name in STATE_NAMES),
    output_fields=tuple(FIELD_INFOS.values()),
    supported_studies=(FREQUENCY_RESPONSE_STUDY,),
    default_study={'type': FREQUENCY_RESPONSE_STUDY,
                   'settings': {'frequency_start': 1000.0, 'frequency_stop': 20000.0, 'n_frequencies': 10}},
    create=_create,
    validate=_validate,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    dimensions=(2,),
    solver_roles={'linear': THERMOVISCOUS_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host assembly; cuDSS or host factors; the state arrays on the Domain's xp
    grids=_GRIDS,
    mesh_method=_mesh_method,
)


def _selftest_cases():
    from .selftests_thermoviscous_full import THERMOVISCOUS_FULL_SELFTEST_CASES
    return THERMOVISCOUS_FULL_SELFTEST_CASES


def register(registry):
    """The thermoviscous_acoustics type, then its selftest loader."""
    registry.register_physics(THERMOVISCOUS_ACOUSTICS)
    registry.register_selftests(_selftest_cases)
