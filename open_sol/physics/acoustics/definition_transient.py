"""Model-layer definition of the 'pressure_acoustics_transient' physics type (time-domain pressure acoustics on triangle
and tetrahedron meshes: settings, time-signal features, validation, estimates) and its selftest loader; registered by
physics/acoustics/definition.register."""
import math

from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT32_BYTES, FLOAT64_BYTES, MemoryEstimate, host_real_lu_bytes, solver_item
from ...core.monitors import probe_result
from ...fem.diffusion import FEM_FILL_FACTOR, lagrange_entries_per_dof
from ...fem.diffusion3d import FEM_FILL_FACTOR_3D
from ...model.definition_helpers import (AXISYMMETRIC, AXISYMMETRIC_SPACE_SETTINGS, DIFFUSION_DIRECT_BACK_ENDS,
                                         DISCRETIZATION_PARAM, axisymmetric_issues, cudss_external, element_order,
                                         element_term_ops, geometry_param, is_axisymmetric, numpy_calls, plain_number,
                                         reports_model_checks, resolved_back_end, selected_material_data,
                                         tetrahedron_term_ops, validate_points_inside)
from ...model.schema import (TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType, SolverRole, feature_path,
                             solver_backend)
from ...solvers.sparse_direct import CUDSS_BACK_ENDS, scipy_available
from .definition import ELASTIC_WAVES
from .definition_coupling import FEATURE as COUPLING_FEATURE
from .definition_coupling import SOLID_PHYSICS_PARAMS as _COUPLING_SOLID_PARAMS
from .definition_coupling import coupled, coupled_size, validate_coupling
from .signals import SIGNAL_KINDS, Signal
from .solver_harmonic_fem import ACOUSTIC_HARMONIC_SCHEMA
from .solver_transient_fem import FIELD_INFOS, MOTION_QUANTITIES, SCHEMES, STATE_NAMES

TYPE_NAME = 'pressure_acoustics_transient'   # = selftests_transient.TYPE_NAME (selftests never import this)
INSTANCE_NAME = 'pressure_acoustics_transient'
_GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
# 'linear' role: the Newmark matrix c0 M + c3 C + K (real symmetric positive definite) factorised once per step size
# and the M_ff of the initial acceleration, both by factorize_host (host SuperLU, cuDSS, MUMPS / PARDISO); the explicit
# scheme never uses it
TRANSIENT_LINEAR_ROLE = SolverRole('general', 'sparse_direct', precisions=('double',),
                                   setting_choices={'back_end': DIFFUSION_DIRECT_BACK_ENDS})
_ELASTIC_PROPERTIES = {param.name: param for param in ELASTIC_WAVES.material_properties}
_MATERIAL_PROPERTIES = (_ELASTIC_PROPERTIES['rho'], _ELASTIC_PROPERTIES['sound_speed'])
_MIN_ELEMENTS_PER_WAVELENGTH = {1: 10.0, 2: 5.0}   # resolution warning (P1 / P2)
_MIN_STEPS_PER_PERIOD = 20.0   # Newmark phase error ~ (omega dt)^2 / 12 per radian: 20 steps ~ 0.8 %
# highest significant frequency of a signal [Hz] (spectrum 1e-3 of its peak): gaussian exp(-(pi f w)^2) ->
# sqrt(ln 1e3) / (pi w); ricker ~3 f; a tone burst f (1 + 4 / cycles) (its Hann window); a sine f
_GAUSSIAN_BAND = math.sqrt(math.log(1e3)) / math.pi
_RICKER_BAND = 3.0
_TONE_BURST_BAND = 4.0
# dt_cfl ~ this x h_min / c_max of the Gershgorin bound on P1 triangles (equilateral: 1 / sqrt(2)) / Kuhn tetrahedra
# (h the cube side; uncalibrated)
_EXPLICIT_CFL_SHAPE = {2: 0.7, 3: 0.35}
_HOST_VECTORS_PER_DOF = 14  # float64 active vectors of a step (p, v, a, previous p, integral, loads, rhs, temporaries)
_HOST_CSR_COPIES = 6        # K, M, the restricted row blocks and the Newmark matrix / its free block (uncalibrated)
_NEWMARK_STEP_BYTES_PER_DOF = 260   # rhs combination, Newmark update, energy tallies (bytes read + written)
_EXPLICIT_STEP_BYTES_PER_DOF = 200  # leapfrog update and tallies
_CSR_ENTRY_BYTES = 12               # float64 value + int32 column per stored entry of one product
_STEP_NUMPY_CALLS = 40
# device steps (transient_device; boundary-sized arrays and signal tables left out): float64 vectors + int32 arrays per
# dof kept, bytes per dof read / written, launches and Python calls per step
_DEVICE_EXPLICIT_BYTES_PER_DOF = 4 * 8 + 2 * 4    # p, p-, integral, gain; row starts, special
_DEVICE_EXPLICIT_READ, _DEVICE_EXPLICIT_WRITTEN = 40, 16
_DEVICE_NEWMARK_BYTES_PER_DOF = 7 * 8 + 4 * 4     # p, v, a, q, integral, rhs, solution; row starts, 3 index maps
_DEVICE_NEWMARK_READ, _DEVICE_NEWMARK_WRITTEN = 76, 48
_DEVICE_EXPLICIT_LAUNCHES, _DEVICE_NEWMARK_LAUNCHES = 2, 4
_DEVICE_EXPLICIT_CALLS, _DEVICE_NEWMARK_CALLS = 5, 25   # explicit: launches in step graphs, the host mirrors remain
_DEVICE_EXPLICIT_FLOPS, _DEVICE_NEWMARK_FLOPS = 8, 24   # per dof besides the 2 per entry of the product

# ---- settings ----
_GEOMETRY_PARAM = geometry_param(
    'a fluid uniform along z; point sources are line sources, energies per metre of depth',
    'azimuthal order 0; energies per radian',
    'point sources are line sources along the depth.',
    'A point source on the axis is a point source, elsewhere a ring around the axis.',
    axis_text='a boundary condition there does nothing; validation warns')
_SCHEME_PARAM = Param(
    'scheme', 'choice', 'newmark', label='Time stepping', choices=SCHEMES,
    choice_labels=(('newmark', 'Implicit (Newmark)'), ('explicit', 'Explicit (central difference)')),
    help='newmark: implicit average-acceleration Newmark (beta 1/4, gamma 1/2), unconditionally stable and free of '
         'numerical damping, one sparse factorisation per step size (linear role) and one solve per step; phase error '
         '~(omega dt)^2 / 12 per radian (validation warns below 20 steps per period of the fastest source). explicit: '
         'central difference on the lumped P1 mass (discretization linear only), no solve, step limited by the CFL '
         'bound courant x 2 / sqrt(max row sum |K| / M_L) of the built mesh (the smallest element rules).',
    tip='How the solution moves forward in time.\n\n- Implicit: any step size is stable; one matrix solve per step.\n'
        '- Explicit: no solves, but the step must be small enough for the smallest element (linear elements only).')
_TIME_STEP_PARAM = Param(
    'time_step', 'float', 1e-5, label='Time step', unit='s', min=0.0, min_exclusive=True,
    help='Newmark: the step (dt_limit); explicit: an upper bound, the CFL step of the mesh rules when smaller. '
         'Resolve the fastest source: >= 20 steps per period of its highest frequency (validation warns).',
    tip='Largest step in time.\n\nAbout 1/20 of the period of the highest frequency you excite, or less.')
_COURANT_PARAM = Param(
    'courant', 'float', 0.9, label='Courant factor', unit='1', min=0.0, min_exclusive=True, max=1.0,
    visible_if=(('scheme', ('explicit',)),),
    help='Explicit only: fraction of the Gershgorin CFL bound 2 / sqrt(max_i sum_j |K_ij| / M_L,ii) used as the step '
         '(the bound is already at or below the true stability limit).',
    tip='Fraction of the largest stable explicit step that is used; 0.9 is typical.')
_SETTINGS = (_GEOMETRY_PARAM, DISCRETIZATION_PARAM, _SCHEME_PARAM, _TIME_STEP_PARAM, _COURANT_PARAM)


# ---- signal params ----
def _signal_params(quantity, unit, default, space_units=()) -> tuple:
    """The time-signal params of a feature driving `quantity` [unit]: kind, amplitude, frequency, delay, width,
    cycles (signals.Signal)."""
    visible = {kind: (('signal', (kind,)),) for kind in SIGNAL_KINDS}
    return (
        Param('signal', 'choice', 'gaussian_pulse', label='Signal', choices=SIGNAL_KINDS,
              choice_labels=(('gaussian_pulse', 'Gaussian pulse'), ('ricker', 'Ricker wavelet'),
                             ('sine', 'Continuous sine'), ('tone_burst', 'Tone burst')),
              help=f'Time course of the {quantity}: gaussian_pulse A exp(-((t - delay) / width)^2); ricker A (1 - 2 '
                   'u^2) exp(-u^2), u = pi frequency (t - delay); sine A sin(2 pi frequency t) from t = 0; tone_burst '
                   'A sin(2 pi frequency t) sin^2(pi t / T), T = cycles / frequency, 0 after T.',
              tip=f'Shape of the {quantity} in time.'),
        Param('amplitude', 'float', default, label='Amplitude', unit=unit, space_units=space_units,
              help=f'Peak A of the {quantity}.', tip=f'Peak {quantity}.'),
        Param('frequency', 'float', 1000.0, label='Frequency', unit='Hz', min=0.0, min_exclusive=True,
              visible_if=visible['ricker'] + visible['sine'] + visible['tone_burst'],
              help='Centre (ricker: peak) frequency of the signal.', tip='Frequency of the signal.'),
        Param('delay', 'float', 5e-4, label='Delay', unit='s', min=0.0,
              visible_if=visible['gaussian_pulse'] + visible['ricker'],
              help='Time of the pulse centre; >= 3 widths (ricker: 1.2 / frequency) so the pulse starts from ~0.',
              tip='Time at which the pulse peaks.'),
        Param('width', 'float', 1e-4, label='Pulse width', unit='s', min=0.0, min_exclusive=True,
              visible_if=visible['gaussian_pulse'],
              help='Gaussian width w (1/e half width); its spectrum reaches 1e-3 of the peak at 0.84 / w Hz.',
              tip='Duration of the pulse.'),
        Param('cycles', 'float', 4.0, label='Cycles', unit='1', min=0.0, min_exclusive=True,
              visible_if=visible['tone_burst'], help='Carrier cycles of the Hann-windowed burst.',
              tip='Number of oscillations in the burst.'),
    )


def _signal(values) -> Signal:
    return Signal(values['signal'], amplitude=float(values['amplitude']), frequency=float(values['frequency']),
                  delay=float(values['delay']), width=float(values['width']), cycles=float(values['cycles']))


def _signal_band(values) -> float:
    """Highest significant frequency [Hz] of a feature's signal (constants above)."""
    kind = values['signal']
    if kind == 'gaussian_pulse':
        return _GAUSSIAN_BAND / float(values['width'])
    if kind == 'ricker':
        return _RICKER_BAND * float(values['frequency'])
    if kind == 'tone_burst':
        return float(values['frequency']) * (1.0 + _TONE_BURST_BAND / float(values['cycles']))
    return float(values['frequency'])


_PRESSURE_PARAMS = _signal_params('held pressure', 'Pa', 1.0)
_IMPEDANCE_PARAMS = (
    Param('impedance', 'float', None, label='Acoustic impedance', unit='Pa s/m', min=0.0, min_exclusive=True,
          optional=True,
          help='Specific impedance Z = p / v_n (v_n out of the fluid), real; empty = rho c of the adjacent fluid '
               'element: the first-order absorber, exact at normal incidence, reflecting more at grazing angles.',
          tip='Pressure over the normal velocity at the boundary; empty absorbs a wave arriving straight on.'),
)
_MOTION_PARAMS = (
    Param('quantity', 'choice', 'velocity', label='Given quantity', choices=MOTION_QUANTITIES,
          choice_labels=(('velocity', 'Normal velocity'), ('acceleration', 'Normal acceleration')),
          help='Inward normal motion given by the signal: velocity v_in(t) (the load is its exact derivative) or '
               'acceleration a_in(t) [the amplitude unit is then m/s^2].',
          tip='Whether the signal is the speed or the acceleration of the wall into the fluid.'),
) + _signal_params('inward normal velocity (acceleration)', 'm/s', 1e-3)
_POINT_SOURCE_PARAMS = _signal_params('volume flow rate Q(t)', 'm^3/s', 1e-6, space_units=(('planar', 'm^2/s'),))
_COUPLING_PARAMS = _COUPLING_SOLID_PARAMS + (
    Param('solid_drive', 'bool', False, label='Drive the solid',
          help="On: the solid physics' loads and prescribed displacements are amplitudes x the signal below (unit "
               'amplitude 1 keeps them as given at the signal peak); off: the solid has none (an error otherwise) and '
               'only the fluid features drive the system.',
          tip='Whether the loads set on the solid push it over time, following the signal below.'),
) + _signal_params('scale of the solid loads and prescribed displacements', '1', 1.0)
_COUPLING_FACTOR_ITEM = 'structure coupling: monolithic Newmark factor (real SuperLU FEM heuristic, bounded)'
_COUPLING_COPIES_ITEM = 'structure coupling: monolithic M, C, K and Newmark matrix copies (CSR, bounded)'
_INITIAL_PARAMS = (
    Param('pressure', 'float', 0.0, label='Initial pressure', unit='Pa', field_dependent=True,
          help='p at t = 0 on the dofs of the selected domains (an expression of x, y (3D: z): its nodal '
               'interpolant); later '
               'features win shared dofs; the fluid starts at rest (p_t = 0, v = 0).',
          tip='Sound pressure at the start, for example a Gaussian pulse exp(-((x - 0.5) / 0.03)^2).'),
)


# ---- apply / result callbacks (worker thread) ----
def _three_d(ctx):
    return ctx.domain.grid_kind == TETRAHEDRON_MESH


def _boundary_entities(ctx, selection):
    """Mesh entities (2D edges, 3D faces) of the selected domain objects' outlines / interfaces; None without one."""
    if not selection.objects:
        return None
    return ctx.boundary_faces(selection.objects) if _three_d(ctx) else ctx.boundary_edges(selection.objects)


def _point_position(ctx, name):
    return ctx.point_position(name) if _three_d(ctx) else ctx.point(name)


def _make_boundary_apply(kind):
    def apply(ctx, solver, feature_spec, values, selection):
        options = {}
        if kind == 'pressure':
            options['signal'] = _signal(values)
        elif kind == 'impedance':
            options['impedance'] = values['impedance']
        elif kind == 'motion':
            options['signal'], options['quantity'] = _signal(values), values['quantity']
        for face in selection.outer_faces:
            solver.add_boundary(face, kind, **options)
        entities = _boundary_entities(ctx, selection)
        if entities is not None and len(entities):
            solver.add_boundary(entities, kind, **options)
        return None
    return apply


def _apply_obstacle(ctx, solver, feature_spec, values, selection):
    solver.add_obstacle(to_host(ctx.domain_mask(selection.entities)))
    return None


def _single_point(feature_spec, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"feature '{feature_spec.name}' needs exactly one point object, got {len(selection.objects)}")
    return selection.objects[0]


def _apply_point_source(ctx, solver, feature_spec, values, selection):
    solver.add_point_source(_point_position(ctx, _single_point(feature_spec, selection)), _signal(values))
    return None


def _apply_initial_pressure(ctx, solver, feature_spec, values, selection):
    from .definition_harmonic import point_function   # numbers stay numbers, expressions become f(points)
    solver.add_initial_pressure(to_host(ctx.domain_mask(selection.entities)),
                                point_function(values['pressure'], ctx.parameters))
    return None


def _apply_structure_coupling(ctx, solver, feature_spec, values, selection):
    # lazy: loads the mechanics solver; tetrahedra: the solid_mechanics_3d interface (structure_coupling3d)
    if _three_d(ctx):
        from .structure_coupling3d import TransientStructureCoupling3D as coupling_class
    else:
        from .structure_coupling_transient import TransientStructureCoupling as coupling_class
    coupling = coupling_class(feature_spec.name, values['solid_physics'], to_host(ctx.domain_mask(selection.entities)),
                              ctx.sim.physics, signal=_signal(values) if values['solid_drive'] else None)
    solver.add_structure_coupling(coupling)
    return coupling


def _validate_structure_coupling(vctx, physics_spec, feature_spec, values):
    """validate_coupling for the time_dependent study, and the Newmark scheme."""
    issues = validate_coupling(vctx, physics_spec, feature_spec, values, TIME_DEPENDENT_STUDY)
    physics_type = vctx.registry.physics_type(physics_spec.type)
    settings = vctx.values(physics_type.settings, physics_spec.settings)
    if settings and settings['scheme'] != 'newmark':
        issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                            'structure_coupling steps the monolithic fluid-solid system with Newmark: set scheme '
                            'newmark'))
    solid = next((spec for spec in vctx.spec.physics if spec.name == values['solid_physics']), None)
    if solid is not None and solid.type in ('solid_mechanics', 'solid_mechanics_3d'):
        # the solid's step hands over to the coupling, whose Newmark step refuses at run time what it does not carry
        # (DynamicSolid._check_transient_coupling): report it here
        from ..mechanics.definition_dynamics import transient_coupling_refusals
        refused = transient_coupling_refusals(vctx, solid)
        if refused:
            issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                                f"structure_coupling steps '{solid.name}' with the fluid (Newmark, undamped, from "
                                f"rest, its own drive signal) and does not take {', '.join(refused)}: remove them "
                                'from the solid'))
    return issues


def _coupling_memory_estimate(values, n_selected_cells, mesh, context):
    """Bounded (the whole mesh as fluid and solid, quadratic): the real unsymmetric SuperLU factor of the monolithic
    Newmark matrix (host heuristic x the FEM fill; booked as the host bound on every back end) and the CSR copies of M,
    C, K, their free rows and the Newmark matrix (uncalibrated)."""
    if mesh is None or mesh.kind not in _GRIDS:
        return MemoryEstimate()
    dimensions = _mesh_dimensions(mesh)
    fill = FEM_FILL_FACTOR_3D[2] if dimensions == 3 else FEM_FILL_FACTOR
    unknowns, entries = coupled_size(mesh, 2)
    return MemoryEstimate.from_items(host_items=(
        (solver_item('linear', _COUPLING_FACTOR_ITEM), int(fill * host_real_lu_bytes(int(unknowns),
                                                                                      dimensions=dimensions))),
        (_COUPLING_COPIES_ITEM, int(_HOST_CSR_COPIES * _CSR_ENTRY_BYTES * entries)),
        ('structure coupling: Newmark state x, v, a and step vectors (float64)',
         int(_HOST_VECTORS_PER_DOF * FLOAT64_BYTES * unknowns))))


def _apply_probe(ctx, solver, feature_spec, values, selection):
    return solver.add_pressure_probe(_point_position(ctx, _single_point(feature_spec, selection)))


def _probe_result(session, solver, probe, feature_spec, options):
    return probe_result(probe, unit='Pa')


# ---- physics factory ----
def _create(ctx, physics_spec, values):
    """PressureAcousticsTransientPhysics (triangles) / PressureAcousticsTransientPhysics3D (tetrahedra) with the
    'linear' role (Newmark), the order, geometry and stepping settings."""
    options = dict(scheme=values['scheme'], time_step=values['time_step'], courant=values['courant'])
    linear = ctx.solvers(physics_spec.name).get('linear')
    if _three_d(ctx):
        from .solver_transient_fem3d import PressureAcousticsTransientPhysics3D   # lazy: solver code at create only
        return PressureAcousticsTransientPhysics3D(ctx.domain, element_order(values), linear, **options)
    from .solver_transient_fem import PressureAcousticsTransientPhysics
    return PressureAcousticsTransientPhysics(ctx.domain, element_order(values), linear,
                                             axisymmetric=is_axisymmetric(values), **options)


def _mesh_dimensions(mesh) -> int:
    return 3 if mesh.kind == TETRAHEDRON_MESH else 2


def _steps_in_time(settings_values):
    return True


# ---- validation (CPU only) ----
def _material_issues(vctx, physics_spec, path):
    """Once per model: no selected material sets both rho and sound_speed (error)."""
    if not reports_model_checks(vctx, physics_spec, TYPE_NAME):
        return []
    for _, properties, _ in selected_material_data(vctx.spec, unresolved=True):
        if properties is None or ('rho' in properties and 'sound_speed' in properties):
            return []
    return [Issue('error', path, 'no selected material sets both a density (rho) and a sound speed (sound_speed): '
                                 'nothing carries sound (air: 1.2 kg/m^3, 343 m/s)')]


def _source_band(vctx, physics_spec):
    """Highest significant frequency [Hz] over the enabled signal features (None without one)."""
    feature_types = {feature.name: feature for feature in _FEATURES}
    band = None
    for feature in physics_spec.features:
        feature_type = feature_types.get(feature.type)
        if not feature.enabled or feature_type is None or not any(param.name == 'signal'
                                                                  for param in feature_type.params):
            continue
        values = vctx.values(feature_type.params, feature.params)
        if not values or values.get('solid_drive') is False:   # reported by the param checks / an undriven coupling
            continue
        try:
            value = _signal_band(values)
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        band = value if band is None else max(band, value)
    return band


def _slowest_speed(vctx):
    """Slowest plain material sound speed [m/s] (None when none resolves)."""
    slowest = None
    for _, properties, _ in selected_material_data(vctx.spec):
        speed = plain_number(properties.get('sound_speed'), vctx.parameters)
        if speed and speed > 0.0:
            slowest = speed if slowest is None else min(slowest, speed)
    return slowest


def _resolution_issues(vctx, physics_spec, settings_values, path):
    """Warnings: the largest element spans more than 1 / _MIN_ELEMENTS_PER_WAVELENGTH of the shortest wavelength of
    the sources (slowest plain sound speed), or a Newmark step resolves the fastest source by fewer than
    _MIN_STEPS_PER_PERIOD steps."""
    band = _source_band(vctx, physics_spec)
    if band is None or not band > 0.0:
        return []
    issues = []
    slowest = _slowest_speed(vctx)
    mesh = vctx.mesh
    order = element_order(settings_values)
    if slowest is not None and mesh is not None:
        per_wavelength = slowest / band / float(mesh.dx_max)
        minimum = _MIN_ELEMENTS_PER_WAVELENGTH[order]
        if per_wavelength < minimum:
            issues.append(Issue('warning', path, f'only {per_wavelength:.3g} elements per shortest source wavelength '
                                                 f'({slowest:g} m/s at {band:.6g} Hz over elements up to '
                                                 f'{float(mesh.dx_max):.4g} m); use >= {minimum:g} or the pulse '
                                                 'disperses'))
    steps = 1.0 / (band * float(settings_values['time_step']))
    if settings_values['scheme'] == 'newmark' and steps < _MIN_STEPS_PER_PERIOD:
        issues.append(Issue('warning', path, f'time_step {settings_values["time_step"]:.4g} s gives {steps:.3g} steps '
                                             f'per period at {band:.6g} Hz, the highest significant source frequency; '
                                             f'use >= {_MIN_STEPS_PER_PERIOD:g} (Newmark lags the phase by ~(omega '
                                             'dt)^2 / 12 per radian)'))
    return issues


def _validate(vctx, physics_spec, settings_values):
    """Physics rules: no axisymmetric 3D, explicit needs linear elements, Newmark needs scipy, materials, resolution,
    the (r, z) axis."""
    path = ('physics', physics_spec.name)
    if not settings_values:
        return []
    issues = []
    if vctx.spec.is_3d and is_axisymmetric(settings_values):
        issues.append(Issue('error', path, "geometry 'axisymmetric' is a 2D setting: a 3D model is solved in full; set "
                                           'it to planar'))
    if settings_values['scheme'] == 'explicit' and element_order(settings_values) != 1:
        issues.append(Issue('error', path, 'the explicit scheme lumps the P1 mass (P2 row sums are not all positive): '
                                           'set discretization linear, or use scheme newmark'))
    if settings_values['scheme'] == 'newmark' and not scipy_available():
        issues.append(Issue('error', path, 'the newmark scheme factorises with scipy (host SuperLU) or cuDSS on host '
                                           'operators, and scipy is not installed: pip install scipy'))
    issues.extend(_material_issues(vctx, physics_spec, path))
    issues.extend(_resolution_issues(vctx, physics_spec, settings_values, path))
    if is_axisymmetric(settings_values) and not vctx.spec.is_3d:
        issues.extend(axisymmetric_issues(vctx, physics_spec, path, TYPE_NAME))
    return issues


# ---- estimates (CPU) ----
def _counts(settings_values, mesh) -> tuple:
    """(order, full-map dofs, stored CSR entries) of a mesh estimate."""
    order = element_order(settings_values)
    dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
    return order, dofs, int(round(lagrange_entries_per_dof(mesh, order) * dofs))


def _device_steps(settings_values, context) -> bool:
    """Whether the steps run on the device (the estimates' twin of solver_transient_fem `_device_stepper`): the gpu
    backend without a structure coupling, and for the newmark scheme a cuDSS back end (one that falls back to SuperLU
    is not foreseen)."""
    if solver_backend(context.spec) != 'gpu' or coupled(context):
        return False
    return settings_values['scheme'] == 'explicit' or resolved_back_end(context.solvers) in CUDSS_BACK_ENDS


def _memory_estimate(settings_values, mesh, context):
    """Per-element state; host K, M, (C) copies and step vectors; Newmark: the real factor of c0 M + c3 C + K (host
    SuperLU heuristic x the FEM fill (3D: FEM_FILL_FACTOR_3D), or a cuDSS factor outside the pool) and transiently the
    M_ff factor of the initial acceleration (uncalibrated); device steps: one product matrix and the step vectors on
    the device too (the host copies stay: assembly, energy and field reads)."""
    if mesh.kind not in _GRIDS:   # refused by validation
        return MemoryEstimate()
    order, dofs, entries = _counts(settings_values, mesh)
    dimensions = _mesh_dimensions(mesh)
    fill = FEM_FILL_FACTOR_3D[order] if dimensions == 3 else FEM_FILL_FACTOR
    elements = int(mesh.n_elements)
    host_items = [('operators K, M (+ C) and their restricted blocks (CSR)', _HOST_CSR_COPIES * 12 * entries),
                  ('step vectors (float64 per active dof)', _HOST_VECTORS_PER_DOF * FLOAT64_BYTES * dofs)]
    factors = ()
    if settings_values['scheme'] == 'newmark':
        cudss = resolved_back_end(context.solvers) in CUDSS_BACK_ENDS
        if cudss:
            factors = ((solver_item('linear', 'cuDSS factor of c0 M + c3 C + K'), dofs, entries, FLOAT64_BYTES,
                        dimensions, False),)
        else:
            host_items.append((solver_item('linear', 'real SuperLU factor of c0 M + c3 C + K (FEM heuristic, '
                                                     'uncalibrated)'),
                               int(fill * host_real_lu_bytes(dofs, dimensions=dimensions))))
    run_items = ()   # allocated at the first step
    if _device_steps(settings_values, context):
        name, per_dof = (('K', _DEVICE_EXPLICIT_BYTES_PER_DOF) if settings_values['scheme'] == 'explicit'
                         else ('M', _DEVICE_NEWMARK_BYTES_PER_DOF))
        run_items = ((f'device steps: {name} (CSR float64) and the step vectors',
                      _CSR_ENTRY_BYTES * entries + per_dof * dofs),)
    return MemoryEstimate.from_items(
        (('element state (1 x float32)', FLOAT32_BYTES * elements),), host_items=tuple(host_items), run_items=run_items,
        **cudss_external(factors))


def _explicit_step_estimate(mesh, context) -> float | None:
    """Estimated explicit step [s] (_EXPLICIT_CFL_SHAPE x h_min / c_max of the plain material speeds), None when no
    speed resolves."""
    fastest = None
    for _, properties, _ in selected_material_data(context.spec):
        speed = plain_number(properties.get('sound_speed'), context.parameters)
        if speed and speed > 0.0:
            fastest = speed if fastest is None else max(fastest, speed)
    if fastest is None:
        return None
    return _EXPLICIT_CFL_SHAPE[_mesh_dimensions(mesh)] * float(mesh.dx_min) / fastest


def _time_estimate(settings_values, mesh, context):
    """Build (K, M assembly), per step the products and updates (Newmark: M / C row products, the rhs and update;
    explicit: the K product and leapfrog update; host streams, or the fused launches of device steps) and, Newmark, the
    'linear' role: one factorisation (two when the initial state is not at rest: bounded) and one solve per step; the
    explicit step from an estimated CFL bound (uncalibrated)."""
    if mesh.kind not in _GRIDS:
        return te.TimeEstimate(not_estimated=('pressure_acoustics_transient on a rectangular-cell mesh',))
    order, dofs, entries = _counts(settings_values, mesh)
    elements = int(mesh.n_elements)
    dimensions = _mesh_dimensions(mesh)
    seconds = ('solvers', context.name, 'counters', 'assembly_seconds')
    if dimensions == 3:   # fem.assembly3d affine reference forms (tetrahedron_term_ops, no PML shell)
        term = dict(elements=elements, stretched=0.0, dofs=dofs, order=order, value_bytes=8)
        operator_ops = (*tetrahedron_term_ops(degree=max(2 * order - 2, 1), kind='stiffness', **term),
                        *tetrahedron_term_ops(degree=2 * order, kind='mass', **term))
    else:
        axisymmetric = is_axisymmetric(settings_values)
        term = dict(elements=elements, dofs=dofs, order=order, pml=False, axisymmetric=axisymmetric, value_bytes=8)
        axis = int(axisymmetric)
        operator_ops = (*element_term_ops(degree=max(2 * order - 2 + axis, 2), kind='stiffness', **term),
                        *element_term_ops(degree=2 * order + axis, kind='mass', **term))
    build = te.TimeItem('stiffness and mass assembly', 'assembly', 1.0, 'exact',
                        (*operator_ops, te.HostStream(4.0 * _CSR_ENTRY_BYTES * entries)),
                        counter=('solvers', context.name, 'counters', 'assemblies'), seconds_counter=seconds)
    substeps = ('solvers', context.name, 'counters', 'substeps')
    missing = ()
    on_device = _device_steps(settings_values, context)
    if settings_values['scheme'] == 'newmark':
        dt = float(settings_values['time_step'])
        unknowns, nnz = float(dofs), float(entries)
        label = 'Newmark right-hand side, update and energy tallies'
        if coupled(context):   # the monolithic fluid-solid system (bounded: the whole mesh as both)
            unknowns, nnz = coupled_size(mesh, order)
            label = 'coupled fluid-solid Newmark right-hand side and update (bounded)'
        ops = (te.HostStream(2.0 * _CSR_ENTRY_BYTES * nnz + _NEWMARK_STEP_BYTES_PER_DOF * unknowns),
               numpy_calls(_STEP_NUMPY_CALLS))
        if on_device:
            ops = _device_step_ops(unknowns, nnz, _DEVICE_NEWMARK_READ, _DEVICE_NEWMARK_WRITTEN,
                                   _DEVICE_NEWMARK_FLOPS, _DEVICE_NEWMARK_LAUNCHES, _DEVICE_NEWMARK_CALLS)
            label += ' (device)'
        step = te.TimeItem(label, 'step', 1.0, 'exact', ops, per_step=True, counter=substeps)
        cudss = resolved_back_end(context.solvers) in CUDSS_BACK_ENDS
        fill = FEM_FILL_FACTOR_3D[order] if dimensions == 3 else FEM_FILL_FACTOR
        linear = context.solver_work('linear', unknowns=unknowns, nnz=nnz, value_bytes=FLOAT64_BYTES,
                                     dimensions=dimensions, solves=1.0, per_step=True, factorizations=2.0,
                                     factorizations_kind='bounded', factorizations_per_step=False,
                                     factor_scale=fill, solve_scale=fill,
                                     **({} if cudss else {'backend': 'cpu'}))
        return te.combine((te.TimeEstimate((build, step), dt_limit=dt), linear))
    estimated = _explicit_step_estimate(mesh, context)
    dt = float(settings_values['time_step'])
    if estimated is None:
        missing = ('explicit CFL step (no plain sound speed: the time_step bound is used)',)
    else:
        dt = min(dt, float(settings_values['courant']) * estimated)
    label = 'explicit stiffness product and leapfrog update'
    ops = (te.HostStream(_CSR_ENTRY_BYTES * entries + _EXPLICIT_STEP_BYTES_PER_DOF * dofs),
           numpy_calls(_STEP_NUMPY_CALLS))
    if on_device:
        ops = _device_step_ops(dofs, entries, _DEVICE_EXPLICIT_READ, _DEVICE_EXPLICIT_WRITTEN, _DEVICE_EXPLICIT_FLOPS,
                               _DEVICE_EXPLICIT_LAUNCHES, _DEVICE_EXPLICIT_CALLS)
        label += ' (device)'
    step = te.TimeItem(label, 'step', 1.0, 'exact', ops, per_step=True, counter=substeps)
    return te.TimeEstimate((build, step), not_estimated=missing, dt_limit=dt)


def _device_step_ops(dofs, entries, bytes_read, bytes_written, flops, launches, python_calls) -> tuple:
    """Ops of one transient_device step: the fused product and vector updates (bytes and flops per dof besides the 12
    bytes and 2 flops per stored entry), its launches and the Python calls around them."""
    return (te.Elementwise(_CSR_ENTRY_BYTES * float(entries) + bytes_read * float(dofs), bytes_written * float(dofs),
                           launches, flops=2.0 * entries + flops * dofs, flop_bytes=8), te.PythonCalls(python_calls))


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    order = 'quadratic' if element_order(settings_values) == 2 else 'linear'
    if mesh_kind in _GRIDS:
        scheme = ('an implicit Newmark step (one solve per step)' if settings_values.get('scheme') != 'explicit'
                  else 'explicit steps on a lumped mass (no solves, step limited by the smallest element)')
        return f'Finite elements ({order}) for the sound pressure in time, {scheme}.', []
    return ('Needs a triangle mesh (2D) or a tetrahedron mesh (3D).', ['rectangular-cell meshes are not supported'])


# ---- type ----
_FEATURES = (
    FeatureType('rigid_obstacle', 'Rigid obstacle', 'domain_condition', 'domain', apply=_apply_obstacle, grids=_GRIDS,
                summary='Makes the selected domains immovable and impenetrable for sound; sound reflects from their '
                        'surface.',
                description='The selected elements are left out (p = 0 shown there); their outline is sound hard.'),
    FeatureType('sound_hard', 'Sound hard wall', 'boundary_condition', 'boundary', allow_interior=False,
                apply=_make_boundary_apply('hard'), grids=_GRIDS,
                summary='A rigid wall: no air moves through it. Every outer edge is a sound-hard wall unless something '
                        'else is set there.',
                description='n . grad p = 0: the default of every outer face; a later feature on a face wins.'),
    FeatureType('sound_soft', 'Sound soft boundary', 'boundary_condition', 'boundary',
                apply=_make_boundary_apply('soft'), grids=_GRIDS,
                summary='A pressure-release surface where the sound pressure stays zero.',
                description='p = 0 held at every time; the later held value wins shared nodes.'),
    FeatureType('prescribed_pressure', 'Pressure', 'boundary_condition', 'boundary', params=_PRESSURE_PARAMS,
                apply=_make_boundary_apply('pressure'), grids=_GRIDS,
                summary='Holds the sound pressure on the selected boundaries to a time signal.',
                description='p = s(t) held (Newmark: the held dofs follow the Newmark kinematics from the exact '
                            'initial rate and acceleration of s); the later held value wins shared nodes.'),
    FeatureType('impedance', 'Impedance', 'boundary_condition', 'boundary', params=_IMPEDANCE_PARAMS,
                apply=_make_boundary_apply('impedance'), grids=_GRIDS,
                summary='A boundary that absorbs sound, given by its acoustic impedance; empty absorbs a wave '
                        'arriving straight on completely.',
                description='n_out . grad p / rho = -p_t / Z: the damping matrix C = int phi phi / Z ds (Newmark: '
                            'consistent; explicit: lumped).'),
    FeatureType('vibrating_boundary', 'Vibrating wall', 'boundary_condition', 'boundary', params=_MOTION_PARAMS,
                apply=_make_boundary_apply('motion'), grids=_GRIDS,
                summary='A wall moving into and out of the fluid with a given velocity or acceleration over time, '
                        'like a loudspeaker membrane or a piston.',
                description='Inward normal acceleration as a load: n_out . grad p / rho = a_in(t) (a given velocity: '
                            'its exact derivative); sound hard otherwise. A piston of velocity v(t) facing a duct with '
                            'an absorbing far end gives p = rho c v(t - x / c).'),
    FeatureType('point_source', 'Point source', 'source', 'point', params=_POINT_SOURCE_PARAMS,
                object_kinds=('point',), max_entities=1, apply=_apply_point_source, validate=validate_points_inside,
                grids=_GRIDS,
                summary='A small pulsating source at a point whose volume flow rate follows a time signal.',
                description='Monopole Q(t): the load dQ/dt phi_i(x0) (axisymmetric / 2 pi). Free field p = rho '
                            "Q'(t - r / c) / (4 pi r) on the axis of an axisymmetric model. Must lie in a fluid "
                            'element.'),
    FeatureType('initial_pressure', 'Initial pressure', 'domain_condition', 'domain', params=_INITIAL_PARAMS,
                apply=_apply_initial_pressure, grids=_GRIDS,
                summary='The sound pressure in the selected domains at the start, with the fluid at rest.',
                description='p(0) on the dofs of the selected domains (its nodal interpolant), p_t(0) = 0; held '
                            'boundaries override it on their dofs. An initial Gaussian splits into two halves '
                            'travelling either way (d\'Alembert).'),
    FeatureType('pressure_probe', 'Pressure probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                result_kind='timeseries', apply=_apply_probe, result=_probe_result, validate=validate_points_inside,
                grids=_GRIDS,
                summary='Records the sound pressure at a point over time.',
                description='p [Pa] at the point (the element interpolant; 0 in a rigid obstacle) at t = 0 and after '
                            'every sub-step.'),
    FeatureType(COUPLING_FEATURE, 'Structure coupling', 'domain_condition', 'domain', params=_COUPLING_PARAMS,
                apply=_apply_structure_coupling, validate=_validate_structure_coupling,
                memory_estimate=_coupling_memory_estimate, memory_estimate_context=True, grids=_GRIDS,
                summary='Lets the sound and a vibrating solid act on each other over time: the selected solid domains '
                        'of a solid mechanics physics feel the sound pressure, and their motion makes sound.',
                description='Two-way acoustic-structure interaction in time (structure_coupling_transient module '
                            'header): the selected domains (elements of the named solid_mechanics physics on the same '
                            'triangle mesh; tetrahedra: solid_mechanics_3d, structure_coupling3d) leave the fluid; on '
                            'the shared edges (faces) the solid takes the traction -p n and the fluid the normal '
                            "acceleration u'' . n. One monolithic average-acceleration Newmark "
                            "system of [u; p] (M = [[M_s, 0], [-S^T, M_f]], K = [[K_s, w S], [0, K_f]]), one real "
                            "unsymmetric factorisation per step size by this physics' linear role: unconditionally "
                            'stable (no staggering, no added-mass limit). The solid records, shows and reports '
                            'reactions at the coupled time; its loads / prescribed displacements are amplitudes x the '
                            'signal (solid_drive). Newmark scheme, planar plane-strain or axisymmetric m = 0 solids '
                            '(3D: solid_mechanics_3d, not piezoelectric) in the displacement formulation, no '
                            'mechanical loss factor, viscoelastic terms or PML; one coupling per physics and per solid; '
                            'the acoustic energy balance is skipped (selftests '
                            'pressure_acoustics_transient_structure_coupling(_3d): a pulse reflected by an elastic '
                            'layer).'),
)

PRESSURE_ACOUSTICS_TRANSIENT = PhysicsType(
    name=TYPE_NAME,
    label='Pressure Acoustics, transient',
    default_instance_name=INSTANCE_NAME,
    family='',
    group='structural',
    spaces_2d=('planar', AXISYMMETRIC),
    space_settings=AXISYMMETRIC_SPACE_SETTINGS,
    summary='Sound in air or water over time: pulses, bursts and their echoes, with absorbing walls, moving walls and '
            'pressure probes. Planar, rotationally symmetric or 3D.',
    description='Time-domain pressure acoustics (solver_transient_fem module header): (1 / (rho c^2)) p_tt - div(grad '
                'p / rho) = q_t by real Lagrange P1 / P2 on triangles (planar or axisymmetric) or tetrahedra (3D, '
                'solver_transient_fem3d), M p\'\' + C p\' + K p '
                '= f. scheme newmark: implicit average-acceleration Newmark, unconditionally stable, one '
                "factorisation per step size by the 'linear' role; scheme explicit: central difference on the "
                'lumped P1 mass, CFL-limited. Sources and held values follow time signals (gaussian_pulse, ricker, '
                'sine, tone_burst); impedance walls damp (C); outer faces default to sound hard. v = -(1 / rho) grad '
                'int p dt per element; the discrete acoustic energy balance is checked after the run '
                '(acoustic_energy_balance). No time-domain PML (the rho c impedance is the absorber; on tetrahedra a '
                'PML shell padded by another physics stays outside the fluid), mirror features or thermoviscous '
                'losses yet.',
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=_MATERIAL_PROPERTIES,
    material_schema=dict(ACOUSTIC_HARMONIC_SCHEMA),
    state_fields=tuple(FIELD_INFOS[name] for name in STATE_NAMES),
    output_fields=tuple(FIELD_INFOS.values()),
    supported_studies=(TIME_DEPENDENT_STUDY,),
    default_study={'type': TIME_DEPENDENT_STUDY, 'settings': {'duration': 5e-3}},
    create=_create,
    steps_in_time=_steps_in_time,
    validate=_validate,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    dimensions=(2, 3),
    solver_roles={'linear': TRANSIENT_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host assembly; gpu: explicit steps and Newmark ones with cuDSS on the device
    grids=_GRIDS,
    mesh_method=_mesh_method,
)


def _selftest_cases():
    """The pressure_acoustics_transient SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_coupling3d import COUPLING_TRANSIENT_3D_SELFTEST_CASES
    from .selftests_coupling_transient import COUPLING_TRANSIENT_SELFTEST_CASES
    from .selftests_transient import TRANSIENT_SELFTEST_CASES
    from .selftests_transient_device import TRANSIENT_DEVICE_SELFTEST_CASES
    from .selftests_transient3d import TRANSIENT_3D_SELFTEST_CASES
    return (TRANSIENT_SELFTEST_CASES + COUPLING_TRANSIENT_SELFTEST_CASES + TRANSIENT_3D_SELFTEST_CASES
            + COUPLING_TRANSIENT_3D_SELFTEST_CASES + TRANSIENT_DEVICE_SELFTEST_CASES)


def register(registry):
    """The pressure_acoustics_transient type, then its selftest loader."""
    registry.register_physics(PRESSURE_ACOUSTICS_TRANSIENT)
    registry.register_selftests(_selftest_cases)
