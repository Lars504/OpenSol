"""Model-layer definitions of the 'fluid_flow_3d' physics type (D3Q19 lattice Boltzmann on a Domain3D): settings,
features, validation, estimates and the selftest loader; registered by definition.register."""
import math
import re

from ...core.constants import FACES_3D, TENSOR_MESH
from ...core.memory_estimate import BOOL_BYTES, FLOAT32_BYTES, MemoryEstimate, combine
from ...core.mirror import mirror_faces
from ...core.monitors import probe_result
from ...core.solve_method import SolveMethod
from ...core.time_estimate import (TimeEstimate, diffusion_probe_count, explicit_step_estimate,
                                   explicit_step_label)
from ...model.definition_helpers import (STEPPER_ROLE, evaluates_to, face_conflicts, plain_number, point_cells,
                                         reports_model_checks, resolved_stepper_precision, uses_time,
                                         validate_points_inside)
from ...model.geometry import expand_entities
from ...model.schema import (STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType,
                             feature_path)
from ...solvers.explicit_kernels import stepper_precision
from .definition import (FLUID_MATERIAL_PROPERTIES, FLUID_UNSET_VALUES, KE_UPDATE_NUMPY_CALLS, fluid_materials,
                         lattice_flow_method, mirror_plane_issues, normal_force_issues, numpy_twin_step)
from .definition_phase import lattice_real, mirrored_gravity_issues
from .lattice3d import HOST_CELL_BLOCK, N_DIRECTIONS_3D
from .renderer import FluidRenderer3D
from .solver import FLUID_SCHEMA, MACH_WARNING, march_steps_estimate, steady_march_steps
from .phase_field import (INTERFACE_WIDTH_CONSEQUENCE, MAX_INTERFACE_WIDTH, MIN_INTERFACE_WIDTH,
                          THINNEST_INTERFACE)
from .phase_field3d import N_PHASE_DERIVATIVES, PHASE_FIELD_LAUNCHES
from .solver3d import MULTIPHASE_MODELS, PROBE_QUANTITIES_3D, TURBULENCE_MODELS, VISCOSITY_MODELS, FluidPhysics3D

FLUID_3D_TYPE_NAME = 'fluid_flow_3d'   # = selftests3d.FLUID_3D_TYPE_NAME
_LORENTZ_FORCE_COUPLING = 'currents_flow_lorentz_force'   # = physics.potential.mhd.FORCE_COUPLING (not imported)
_BOUNDARY_FEATURES = frozenset({'wall', 'slip_wall', 'inlet_velocity', 'pressure', 'periodic'})
_FACE_FEATURE_KINDS = {'wall': 'wall', 'slip_wall': 'slip', 'inlet_velocity': 'inlet', 'pressure': 'pressure',
                       'periodic': 'periodic'}
# window temporaries (values of the lattice) of one lattice refresh (the float64 kinematic viscosity in place, its
# density divisor and the where() temporaries: 6) or of one equilibrium store (u^2, c.u, the direction, expression
# temporaries: 6)
_REFRESH_TEMPORARY_FLOATS = 6
_AXES = 'xyz'

# ---- settings ----
_SETTINGS = (
    Param('time_mode', 'choice', 'stationary', label='Time dependence', choices=('stationary', 'transient'),
          choice_labels=(('stationary', 'Steady state'), ('transient', 'Transient')),
          tip='How the flow is computed.\n\n'
              '- Steady state: the flow reached after a long time.\n'
              '- Transient: the flow evolves in time from rest.\n\n'
              "Only a 'Time dependent' study runs transient flow; every other study solves the steady state.",
          help='stationary: each solve marches the lattice to a steady state (re-solved only when a material, force '
               'or face changed); transient: lattice steps of dt_lbm per runner step, only in a time_dependent study '
               '(other studies solve the steady state).'),
    Param('relaxation_time', 'float', 1.0, label='Lattice relaxation time', unit='1', min=0.5, min_exclusive=True,
          max=5.0,
          tip='Numerical setting that fixes the time step of the flow solver from the viscosity and the cell size.\n\n'
              'Larger values take larger steps and reach a steady state sooner but allow less flow speed; 1 suits '
              'most models.',
          help='TRT tau+ of the most viscous fluid: dt_lbm = (tau - 1/2) dx^2 / (3 nu_max), nu = viscosity / rho; '
               'other fluids get tau = 1/2 + 3 nu dt_lbm / dx^2. The lattice Mach number sqrt(3) u dt_lbm / dx must '
               'stay small (validation warns above 0.2 for numeric inlet velocities; the run warns above 0.2, fails '
               'above 0.7). Steady results do not depend on tau.'),
    Param('tolerance', 'float', 1e-6, label='Steady-state tolerance', unit='1', min=0.0, min_exclusive=True,
          tip='How close to the final steady flow each steady solve gets, relative to the peak speed.\n\n'
              'Keep 1e-6 in single precision, which cannot get much closer; an explicit solver of double precision '
              'reaches about 1e-12.',
          help='A steady march stops when the remaining velocity change, extrapolated from the geometric decay between '
               'checks, is <= tolerance * peak lattice speed on two checks in a row, or when the change stops '
               'decreasing at the rounding noise (below 1e-5 of the peak in single precision, 2e-14 in double: '
               "explicit_kernels precision 'double'), as laminar_flow."
               ' Single precision adds a rounding error that grows with the cells (channels: ~2e-6 of the peak at 16 '
               'cells across, 4e-5 at 96).'),
    Param('max_steps', 'int', 0, label='Lattice step limit', min=0,
          tip='Largest number of solver steps per steady solve; 0 picks a limit from the grid size.',
          help='Per steady march; 0 = auto: 30 decay times L^2 / (pi^2 nu_lat) of the slowest diffusive mode (L the '
               'longest window axis in cells, doubled on an axis with exactly one slip / pressure face, halved on a '
               'periodic axis). A march hitting the limit keeps its result and logs a warning.'),
)
TURBULENCE_SETTINGS = (
    Param('turbulence_model', 'choice', 'none', label='Turbulence model', choices=tuple(TURBULENCE_MODELS),
          choice_labels=(('none', 'None (laminar)'), ('les_smagorinsky', 'LES: Smagorinsky'),
                         ('mixing_length', 'RANS: mixing length'), ('k_epsilon', 'RANS: k-epsilon')),
          tip='How turbulence smaller than the cells is accounted for.\n\n'
              '- None: the flow is computed as is (laminar flow, or a fully resolved turbulent flow on a very fine '
              'mesh).\n'
              '- LES (Smagorinsky): a time-dependent run resolves the large eddies; the cells drain the energy of the '
              'smaller ones.\n'
              '- RANS (mixing length): the time-averaged flow of a wall-bounded turbulent flow (channels, pipes, '
              'boundary layers) on a coarser mesh.\n'
              '- RANS (k-epsilon): the time-averaged flow with transported turbulence (k, epsilon) and wall '
              'functions, so the first cell may lie in the log layer (y+ 30 to 300); steady runs only.',
          help='Eddy viscosity nu_t added to the molecular one per cell and lattice step, from the local strain rate '
               '|S| = sqrt(2 S:S) of the non-equilibrium stress (tau+ = 1/2 + 3 (nu + nu_t) dt / dx^2 solved in '
               'closed form; TRT magic 3/16 kept per cell). les_smagorinsky is large-eddy simulation: nu_t = (C_s '
               'dx)^2 |S| with the cell as the filter width, no van Driest wall damping, no dynamic procedure (C_s '
               'is constant: too dissipative near walls and in laminar shear); only a transient run resolves eddies, a '
               'steady march returns a steady flow of the strain-dependent viscosity. mixing_length is an algebraic '
               '(zero-equation) RANS closure: nu_t = l^2 |S|, l = min(0.41 d, mixing_length_max), d the distance to the '
               'nearest no-slip surface (solid cells, wall faces; periodic axes wrap, slip faces mirror, inlet / '
               'pressure faces open), without van Driest damping (overestimates nu_t in the viscous sublayer) and '
               'without transport of turbulence (no wall functions: resolve the wall). k_epsilon is the standard '
               'two-equation RANS model (C_mu 0.09, C1 1.44, C2 1.92, sigma_k 1, sigma_eps 1.3, production limited to '
               '20 eps), transported by one fused kernel per lattice step: in a steady march with a local pseudo '
               'time step, in a transient run (URANS) in physical time with the lattice steps (sub-stepped to the '
               'explicit advection-diffusion limit; the start needs an initial_turbulence feature), nu_t = C_mu k^2 / '
               'eps into tau+ per cell; equilibrium wall functions on '
               'the wall faces (log law kappa 0.41, B 5.2 at y1 = dx / 2, linear law below y+ ~11; the wall shear '
               'enters as a force in the first cells and the lattice treats the wall as free slip; k and eps of the '
               'first cell from u_tau). Interior solid cells keep no-slip bounce-back without a wall function '
               '(resolve them or keep them out of the turbulent region); walls must be at rest; no velocity inlets '
               '(no inlet turbulence boundary: drive by body forces or pressure faces, zero-gradient k and eps '
               'there). The march starts with the mixing-length closure, then k and eps from its local equilibrium. '
               'relaxation_time may set a molecular tau+ below the usual limit (high Reynolds numbers): the eddy '
               'viscosity carries the stability, cells without enough are clamped and counted (warning). No k-omega '
               '/ SST, no low-Reynolds damping functions, no realizability limiter.'),
    Param('smagorinsky_constant', 'float', 0.17, label='Smagorinsky constant', unit='1', min=0.0, min_exclusive=True,
          max=1.0,
          tip='Strength of the LES model; 0.1 to 0.2 is usual (0.1 for channel flows, 0.17 for decaying turbulence).',
          help='C_s of les_smagorinsky: nu_t = (C_s dx)^2 |S|; ignored by the other models.'),
    Param('mixing_length_max', 'float', 0.0, label='Largest mixing length', unit='m', min=0.0,
          tip='Upper limit of the mixing length far from walls; 0 for no limit. About 0.09 x the boundary-layer '
              'thickness, or 0.14 x the half-height of a channel or the radius of a pipe.',
          help='Cap of l in mixing_length (Escudier 0.09 delta; Nikuradse ~0.14 h at a channel / pipe centre); 0 = no '
               'cap. Also the length everywhere when the '
               'fluid touches no no-slip surface (otherwise an error). Ignored by the other models.'),
)
_GNF_TEXT = ' Ignored unless viscosity_model is '
VISCOSITY_MODEL_SETTINGS = (
    Param('viscosity_model', 'choice', 'newtonian', label='Viscosity model', choices=tuple(VISCOSITY_MODELS),
          choice_labels=(('newtonian', 'Newtonian'), ('power_law', 'Power law'), ('carreau', 'Carreau'),
                         ('bingham', 'Bingham (regularised)')),
          tip='How the viscosity depends on how fast the fluid is sheared.\n\n'
              '- Newtonian: constant, the material viscosity (water, oils, gases).\n'
              '- Power law: thins (n < 1, polymer melts, blood) or thickens (n > 1) with shear; the material viscosity '
              'is the largest value.\n'
              '- Carreau: the material viscosity at rest, thinning (or thickening) towards a high-shear limit.\n'
              '- Bingham: a yield stress below which the fluid barely flows (paste, mud, toothpaste); the material '
              'viscosity is the plastic viscosity above it.',
          help='Generalized Newtonian viscosity mu(|S|) of the local shear rate |S| = sqrt(2 S:S), from the '
               'non-equilibrium stress of each cell with two fixed-point passes per lattice step from the previous '
               "step's viscosity (exact at a steady state). The material viscosity is the power-law cap, the Carreau "
               'zero-shear mu0 or the Bingham plastic viscosity mu_p and sets dt_lbm (relaxation_time is tau at that '
               'viscosity). power_law: mu = min(K |S|^(n-1), mu_material); carreau: mu = mu_inf + (mu0 - mu_inf) (1 + '
               '(lambda |S|)^2)^((n-1)/2); bingham: Papanastasiou mu = mu_p + tau_y (1 - exp(-m |S|)) / |S| (no '
               'true unyielded plug: the plug is a fluid of viscosity mu_p + tau_y m). One fluid (uniform viscosity '
               'and density; several fluid materials are an error); no turbulence closure with it; no thixotropy or '
               'viscoelasticity. Viscosities below the lattice limit (tau+ < 0.5 + 1e-3) are clamped with a warning: '
               'a strongly thinning fluid needs a larger relaxation_time.'),
    Param('consistency_index', 'float', 0.0, label='Consistency index K', unit='Pa s^n', min=0.0,
          tip='Viscosity of the power-law fluid at a shear rate of 1 per second.',
          help='K of power_law: mu = K |S|^(n-1).' + _GNF_TEXT + 'power_law.'),
    Param('flow_index', 'float', 1.0, label='Flow index n', unit='1', min=0.0, min_exclusive=True, max=2.0,
          tip='Below 1 the fluid thins with shear, above 1 it thickens; 1 is Newtonian.',
          help='n of power_law and carreau.' + _GNF_TEXT + 'power_law or carreau.'),
    Param('carreau_time', 'float', 0.0, label='Carreau time constant', unit='s', min=0.0,
          tip='One over the shear rate at which the Carreau viscosity starts to change.',
          help='lambda of carreau.' + _GNF_TEXT + 'carreau.'),
    Param('viscosity_infinity', 'float', 0.0, label='High-shear viscosity', unit='Pa s', min=0.0,
          tip='Viscosity of the Carreau fluid at very high shear rates, usually below the material viscosity.',
          help='mu_inf of carreau. Above the material viscosity mu0 the fluid thickens with shear (flow_index < 1 '
               'only; runs with a warning).' + _GNF_TEXT + 'carreau.'),
    Param('yield_stress', 'float', 0.0, label='Yield stress', unit='Pa', min=0.0,
          tip='Stress the Bingham fluid needs before it flows freely.',
          help='tau_y of bingham.' + _GNF_TEXT + 'bingham.'),
    Param('regularisation_time', 'float', 0.0, label='Regularisation time', unit='s', min=0.0,
          tip='Papanastasiou parameter m: larger is closer to an ideal Bingham fluid but stiffer for the solver.',
          help='m of the Papanastasiou bingham law: the viscosity at rest is mu_p + tau_y m (keep tau_y m / mu_p '
               '<~ 1e3: a larger ratio slows the steady march).' + _GNF_TEXT + 'bingham.'),
)
_PHASE_TEXT = " Ignored unless multiphase is 'phase_field'."
MULTIPHASE_SETTINGS = (
    Param('multiphase', 'choice', 'none', label='Two fluids', choices=MULTIPHASE_MODELS,
          choice_labels=(('none', 'One fluid'), ('phase_field', 'Two fluids (phase field)')),
          tip='Two fluids that do not mix, such as water under air (a free surface with gravity), oil and water or '
              'a gas bubble in a liquid, with surface tension between them and a contact angle on the walls.\n\n'
              'The fluid material is the first fluid; the second gets its density and viscosity from these settings. '
              "Place them with 'Initial phase'. Needs a transient run in a time-dependent study.",
          help='phase_field: conservative Allen-Cahn phase field phi (1 = the fluid material, 0 = the second fluid; '
               'tanh profile of width interface_width) advected by the lattice velocity, three fused kernels per '
               'lattice step (wetting extension, isotropic D3Q19 derivatives, conservative face-flux update). '
               'Hydrodynamics: velocity-based phase-field LBM (Fakhari et al. 2017) with the density rho = phi rho1 + '
               '(1 - phi) rho2 and the dynamic viscosity linear in phi per cell (TRT rates in the step kernel); the '
               'force density adds the surface tension mu grad phi (mu = 48 sigma / W phi (phi - 1)(phi - 1/2) - 3 '
               'sigma W / 2 lap phi), gravity rho g, the pressure term -p* c_s^2 grad rho and the viscous term nu '
               '(grad u + grad u^T) . grad rho (from the non-equilibrium stress). Density ratios down to ~1e-3 '
               '(water / air) are in the model; spurious currents and the stability margin grow with the ratio (TRT, '
               'not MRT / cumulant: keep relaxation_time near 1 and the interface 4+ cells wide). Wetting: walls and '
               'solid cells take the ghost value phi + cos(theta) 4 / W phi (1 - phi) (theta = contact_angle through '
               'the material fluid; inlet / pressure / slip faces: zero gradient). Transient only (time_mode '
               'transient in a time-dependent study); one fluid material; no turbulence or viscosity model or porous '
               'medium with it; no pressure faces with a density ratio (close the domain with wall / slip faces).'),
    Param('surface_tension', 'float', 0.0, label='Surface tension', unit='N/m', min=0.0,
          tip='Surface tension between the two fluids (water / air 0.072 N/m, water / oil ~0.03 N/m).',
          help='sigma: the Laplace jump 2 sigma / R across a drop of radius R.' + _PHASE_TEXT),
    Param('interface_width', 'float', 4.0, label='Interface width', unit='cells', min=THINNEST_INTERFACE,
          soft_min=MIN_INTERFACE_WIDTH, soft_max=MAX_INTERFACE_WIDTH, soft_consequence=INTERFACE_WIDTH_CONSEQUENCE,
          tip='Thickness of the smeared interface in cells; 3 to 5 is usual (thinner is sharper but less smooth).',
          help='W of the tanh profile phi = (1 + tanh(2 xi / W)) / 2 [cells]. Drops need radii >> W (errors ~ (W / '
               'R)^2).' + _PHASE_TEXT),
    Param('phase_mobility', 'float', 0.02, label='Phase mobility', unit='1', min=0.0, min_exclusive=True,
          max=1.0 / 6.0,
          tip='How fast the interface relaxes to its profile (lattice units); 0.01 to 0.1 is usual.',
          help='M of the Allen-Cahn equation in lattice units (dx^2 / dt_lbm); the explicit update needs M <= 1/6. '
               'Larger M keeps the profile sharper against the flow but adds interface diffusion.' + _PHASE_TEXT),
    Param('contact_angle', 'float', 90.0, label='Contact angle', unit='deg', min=0.0, min_exclusive=True, max=180.0,
          tip='Angle between the walls and the interface, measured through the fluid material: below 90 it wets '
              'the walls, above 90 the second fluid does.',
          help='theta of the wetting condition on wall faces and solid cells (stair-stepped on oblique solids).'
               + _PHASE_TEXT),
    Param('second_viscosity', 'float', 1e-3, label='Viscosity of the second fluid', unit='Pa s', min=0.0,
          min_exclusive=True,
          tip='Dynamic viscosity of the second fluid (the first one is the material viscosity).',
          help='mu_2. dt_lbm follows the larger kinematic viscosity mu / rho of the two fluids (relaxation_time is '
               'tau of that fluid; air has a larger kinematic viscosity than water).' + _PHASE_TEXT),
    Param('second_density', 'float', 0.0, label='Density of the second fluid', unit='kg/m^3', min=0.0,
          tip='Density of the second fluid (air 1.2 kg/m^3); 0 gives it the density of the fluid material.',
          help='rho_2 (0 = rho_1: density matched). Below rho_1 the second fluid is the light phase: a free surface '
               'with gravity, buoyant bubbles. Pressure faces need matched densities.' + _PHASE_TEXT),
    Param('gravity_x', 'float', 0.0, label='Gravity x', unit='m/s^2',
          tip='Gravitational acceleration along x acting on both fluids (rho g).',
          help="g_x of the force density rho(phi) g of the phase field; nonzero needs multiphase 'phase_field' (one "
               'fluid: add a body_force rho g).'),
    Param('gravity_y', 'float', 0.0, label='Gravity y', unit='m/s^2',
          tip='Gravitational acceleration along y acting on both fluids (rho g); -9.81 points down along y.',
          help="g_y of the force density rho(phi) g of the phase field; nonzero needs multiphase 'phase_field'."),
    Param('gravity_z', 'float', 0.0, label='Gravity z', unit='m/s^2',
          tip='Gravitational acceleration along z acting on both fluids (rho g); -9.81 points down along z.',
          help="g_z of the force density rho(phi) g of the phase field; nonzero needs multiphase 'phase_field'."),
)
_GRAVITY_NAMES = ('gravity_x', 'gravity_y', 'gravity_z')


# ---- feature callbacks (worker thread) ----
def _outer_faces(selection):
    return [face for face in selection.outer_faces if face in FACES_3D]


def _apply_wall(ctx, solver, feature_spec, values, selection):
    velocity = tuple(ctx.eval_field(values[f'velocity_{axis}'], dtype=solver.dtype) for axis in _AXES)
    for face in _outer_faces(selection):
        solver.set_wall(face, velocity)
    return None


def _apply_slip(ctx, solver, feature_spec, values, selection):
    for face in _outer_faces(selection):
        solver.set_slip(face)
    return None


def _face_value(ctx, solver, feature_spec, faces, value, param_name, set_face):
    """set_face(face, value) on every face; a value of t: set_face at t = 0, then solver.set_face_value before every
    step (follow_time)."""
    if not uses_time(value):
        evaluated = ctx.eval_field(value, dtype=solver.dtype)
        for face in faces:
            set_face(face, evaluated)
        return
    for face in faces:
        set_face(face, 0.0)

    def set_faces(number):
        for face in faces:
            solver.set_face_value(face, number)

    ctx.follow_time(value, set_faces, solver, f"feature '{feature_spec.name}' {param_name}")


def _apply_inlet(ctx, solver, feature_spec, values, selection):
    _face_value(ctx, solver, feature_spec, _outer_faces(selection), values['velocity'], 'velocity',
                solver.set_velocity_inlet)
    return None


def _apply_pressure(ctx, solver, feature_spec, values, selection):
    _face_value(ctx, solver, feature_spec, _outer_faces(selection), values['pressure'], 'pressure',
                solver.set_pressure)
    return None


def _apply_periodic(ctx, solver, feature_spec, values, selection):
    faces = set(_outer_faces(selection))
    for axis in _AXES:
        if {f'{axis}_lo', f'{axis}_hi'} <= faces:
            solver.set_periodic(axis)
    return None


def _apply_body_force(ctx, solver, feature_spec, values, selection):
    """f_x / f_y / f_z on the selected cells; a component of t changes before every step by the difference."""
    mask = ctx.domain_mask(selection.entities)
    constant = {}
    for axis in _AXES:
        value = values[f'f_{axis}']
        if not uses_time(value):
            constant[axis] = ctx.eval_field(value, mask=mask, dtype=solver.dtype)
            continue
        constant[axis] = 0.0
        applied = [0.0]

        def set_force(number, axis=axis, applied=applied):
            if number != applied[0]:
                change = number - applied[0]
                solver.add_body_force(mask, *(change if name == axis else 0.0 for name in _AXES))
                applied[0] = number

        ctx.follow_time(value, set_force, solver, f"feature '{feature_spec.name}' f_{axis}")
    solver.add_body_force(mask, constant['x'], constant['y'], constant['z'])
    return None


def _apply_initial_velocity(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    solver.set_initial_flow(mask, *(ctx.eval_field(values[name], mask=mask, dtype=solver.dtype)
                                    for name in ('u_x', 'u_y', 'u_z', 'pressure')))
    return None


def _apply_initial_phase(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    solver.set_initial_phase(mask, ctx.eval_field(values['phase'], mask=mask, dtype=solver.dtype))
    return None


def _apply_initial_turbulence(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    solver.set_initial_turbulence(mask, *(ctx.eval_field(values[name], mask=mask) for name in ('k', 'epsilon')))
    return None


def _apply_porous_medium(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    solver.add_porous_medium(mask, *(ctx.eval_field(values[name], mask=mask, dtype=solver.dtype)
                                     for name in _POROUS_PARAMS))
    return None


def _apply_flow_probe(ctx, solver, feature_spec, values, selection):
    cells = point_cells(ctx, feature_spec, selection)
    if len(cells) != 1:
        raise ValueError(f"flow probe '{feature_spec.name}' needs exactly one point object, got {len(cells)}")
    return solver.add_probe(*cells[0], values['component'])


def _flow_probe_result(session, solver, probe, feature_spec, options):
    return probe_result(probe, unit=PROBE_QUANTITIES_3D[probe.field_component])


# ---- validation (CPU only) ----
def _validate_periodic(vctx, physics_spec, feature_spec, values):
    try:
        faces = {name for name in expand_entities(vctx.spec, feature_spec.selection) if name in FACES_3D}
    except (ValueError, KeyError, TypeError):
        return []
    if faces in tuple({f'{axis}_lo', f'{axis}_hi'} for axis in _AXES):
        return []
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  f"a periodic pair selects both faces of one axis (['x_lo', 'x_hi'], ['y_lo', 'y_hi'] or ['z_lo', "
                  f"'z_hi']), got {sorted(faces)}")]


def _validate_wall(vctx, physics_spec, feature_spec, values):
    """A plain non-zero velocity component normal to a selected face is an error (a wall moves along itself)."""
    try:
        faces = [name for name in expand_entities(vctx.spec, feature_spec.selection) if name in FACES_3D]
    except (ValueError, KeyError, TypeError):
        return []
    issues = []
    for face in faces:
        normal = plain_number(values[f'velocity_{face[0]}'], vctx.parameters)
        if normal is not None and normal != 0.0:
            issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                                f'velocity_{face[0]} = {normal:g} m/s is normal to the selected face {face}: a wall '
                                'moves along itself only (use inlet_velocity for flow through a face)'))
    return issues


def _time_mode(vctx, settings_values):
    if vctx.study_type == TIME_DEPENDENT_STUDY and (settings_values or {}).get('time_mode') == 'transient':
        return 'transient'
    return 'stationary'


def _window_widths(mesh):
    """float window cell widths over the three axes of a 3D MeshEstimate."""
    sides = mesh.npml_sides
    widths = list(mesh.dx_cells[sides['x_lo']:mesh.nx - sides['x_hi']])
    widths += list(mesh.dy_cells[sides['y_lo']:mesh.ny - sides['y_hi']])
    if mesh.dz_cells is not None:
        widths += list(mesh.dz_cells[sides.get('z_lo', 0):mesh.nz - sides.get('z_hi', 0)])
    return widths


def _mesh_issues(vctx, path):
    mesh = vctx.mesh
    if mesh is None or getattr(mesh, 'kind', TENSOR_MESH) != TENSOR_MESH:
        return []
    widths = _window_widths(mesh)
    if mesh.uniform and max(widths) <= min(widths) * (1.0 + 1e-6):
        return []
    return [Issue('error', path, f'fluid_flow_3d needs a uniform mesh with cubic cells (the lattice-Boltzmann grid); '
                                 f'the window cells span {min(widths):.4g} .. {max(widths):.4g} m: set the mesh mode '
                                 'to uniform')]


def kinematic_viscosities(vctx, fluids):
    """[nu = viscosity / rho] [m^2/s] of the fluids whose viscosity and density are plain numbers."""
    kinematic = []
    for _, properties in fluids:
        viscosity = plain_number(properties.get('viscosity'), vctx.parameters)
        density = plain_number(properties.get('rho'), vctx.parameters)
        if viscosity is not None and density:
            kinematic.append(viscosity / density)
    return kinematic


def _window_dx(mesh):
    return float(mesh.dx_cells[mesh.npml_sides['x_lo']])


def _mach_issues(vctx, physics_spec, settings_values, kinematic, path):
    """Warning when a numeric inlet velocity reaches a lattice Mach number above MACH_WARNING."""
    if vctx.mesh is None or not settings_values or not kinematic:
        return []
    dx = _window_dx(vctx.mesh)
    dt_lbm = (settings_values['relaxation_time'] - 0.5) * dx * dx / (3.0 * max(kinematic))
    inlet_type = FLUID_FLOW_3D.feature_type('inlet_velocity')
    issues = []
    for feature in physics_spec.features:
        if not feature.enabled or feature.type != 'inlet_velocity':
            continue
        values = vctx.values(inlet_type.params, feature.params)
        velocity = None if values is None else plain_number(values['velocity'], vctx.parameters)
        if velocity is None:
            continue
        mach = math.sqrt(3.0) * abs(velocity) * dt_lbm / dx
        if mach > MACH_WARNING:
            issues.append(Issue('warning', feature_path(physics_spec, feature),
                                f'inlet speed {abs(velocity):.4g} m/s is lattice Mach {mach:.3g} > {MACH_WARNING:g} '
                                f'(dt_lbm {dt_lbm:.4g} s, dx {dx:.4g} m): compressibility errors grow as Ma^2; lower '
                                'relaxation_time or refine the mesh'))
    return issues


def validate_flow_3d(vctx, physics_spec, settings_values):
    """Fluid materials (viscosity with rho), uniform cubic mesh, time mode, faces, inflow balance, lattice Mach."""
    path = ('physics', physics_spec.name)
    issues = []
    if (settings_values or {}).get('time_mode') == 'transient' and vctx.study_type != TIME_DEPENDENT_STUDY:
        issues.append(Issue('info', path, "time_mode 'transient' is ignored outside a time-dependent study: the flow is "
                                          'solved as a steady state'))
    if _time_mode(vctx, settings_values) == 'transient' and getattr(vctx.mesh, 'dt', None):
        issues.append(Issue('error', path, 'transient 3D flow cannot step on the time step of a wave physics in the '
                                           "same time-dependent study: use time_mode 'stationary'"))
    issues.extend(_mesh_issues(vctx, path))
    issues.extend(face_conflicts(vctx, physics_spec, _BOUNDARY_FEATURES, path))
    issues.extend(mirror_plane_issues(vctx, physics_spec, face_kinds_3d(vctx.spec, physics_spec), remedy='slip_wall'))
    issues.extend(normal_force_issues(vctx, physics_spec, FLUID_FLOW_3D.feature_type('body_force')))
    issues.extend(_mirrored_solid_force_issues(vctx, physics_spec, path))
    fluids = fluid_materials(vctx)
    if reports_model_checks(vctx, physics_spec, FLUID_3D_TYPE_NAME):
        if not fluids:
            issues.append(Issue('error', path, 'no selected material has a viscosity > 0, so there is no fluid: set '
                                               "viscosity and rho on the flow region's material"))
        for name, properties in fluids:
            if not evaluates_to(properties.get('rho'), vctx.parameters, lambda value: value > 0.0):
                issues.append(Issue('error', ('material', name),
                                    f"material '{name}' has a viscosity but no density rho > 0: every fluid needs rho"))
    enabled = {feature.type for feature in physics_spec.features if feature.enabled}
    if 'inlet_velocity' in enabled and 'pressure' not in enabled:
        issues.append(Issue('warning', path, 'velocity inlets without any pressure face: the inflow must balance the '
                                             'outflow exactly, else mass accumulates (add a pressure outlet)'))
    issues.extend(_mach_issues(vctx, physics_spec, settings_values, kinematic_viscosities(vctx, fluids), path))
    issues.extend(_turbulence_issues(vctx, physics_spec, settings_values, path, len(fluids)))
    issues.extend(_multiphase_issues(vctx, physics_spec, settings_values, path, len(fluids)))
    issues.extend(_porous_issues(physics_spec, settings_values))
    issues.extend(_initial_turbulence_issues(vctx, physics_spec, settings_values, path))
    return issues


def _mirrored_solid_force_issues(vctx, physics_spec, path):
    """What the solid_force_* a derived value reads count in a model with mirror planes: a warning for a component
    normal to a plane (always 0) and for planes on both faces of an axis (an endless row of images, counted as x 4),
    else an info."""
    planes = sorted(mirror_faces(vctx.spec, physics_spec.name))
    read = sorted({axis for axis in _AXES for derived in vctx.spec.derived_values
                   if re.search(rf'\b{re.escape(physics_spec.name)}_solid_force_{axis}\b', str(derived.expression))})
    if not planes or not read:
        return []
    names = ', '.join(planes)
    issues = [Issue('info', path, f'solid_force_* counts every interior solid and its mirror images across {names} (x '
                                  f'{2 ** len(planes)} the drawn part): a solid that does not touch a plane and its '
                                  'image are separate bodies')]
    normal = [f'solid_force_{axis}' for axis in read if any(face[0] == axis for face in planes)]
    if normal:
        issues.append(Issue('warning', path, f"{', '.join(normal)} = 0: normal to a mirror plane of the model "
                                             f'({names}), where the images pull the other way. For the force on one '
                                             'solid beside the plane draw the full model'))
    both = [axis for axis in _AXES if {f'{axis}_lo', f'{axis}_hi'} <= set(planes)]
    if both:
        issues.append(Issue('warning', path, f"mirror planes on both faces of {', '.join(both)}: the unfolded model "
                                             'repeats without end, and solid_force_* counts x 2 for each face; divide '
                                             'it by the images you do not want'))
    return issues


def _initial_turbulence_issues(vctx, physics_spec, settings_values, path):
    """Transient k_epsilon (URANS) starts from an initial_turbulence feature (error without one); initial_turbulence
    needs transient k_epsilon (the steady march starts from the mixing-length equilibrium)."""
    urans = ((settings_values or {}).get('turbulence_model', 'none') == 'k_epsilon'
             and _time_mode(vctx, settings_values) == 'transient')
    features = [feature for feature in physics_spec.features
                if feature.enabled and feature.type == 'initial_turbulence']
    if urans and not features:
        return [Issue('error', path, "transient turbulence_model 'k_epsilon' (URANS) needs an initial_turbulence "
                                     'feature: the starting k and epsilon of the time-accurate transport')]
    if not urans:
        return [Issue('error', feature_path(physics_spec, feature),
                      "initial_turbulence needs turbulence_model 'k_epsilon' with time_mode 'transient' in a "
                      'time-dependent study (the steady march starts k and epsilon from the mixing-length '
                      'equilibrium)')
                for feature in features]
    return []


def _porous_issues(physics_spec, settings_values):
    """A porous_medium feature takes no k_epsilon (no porous k / eps source terms) and no phase field; Smagorinsky /
    mixing length (eddy viscosity in the Brinkman term) and the viscosity models (Darcy drag with the effective
    viscosity) are allowed."""
    settings_values = settings_values or {}
    models = [f"{name} '{settings_values.get(name)}'" for name, refused in
              (('turbulence_model', 'k_epsilon'), ('multiphase', 'phase_field'))
              if settings_values.get(name) == refused]
    if not models:
        return []
    return [Issue('error', feature_path(physics_spec, feature),
                  f"a porous medium takes no {' / '.join(models)} (k-epsilon has no porous k / eps source terms; the "
                  'phase field no porous momentum)')
            for feature in physics_spec.features if feature.enabled and feature.type == 'porous_medium']


_POROUS_PARAMS = ('permeability', 'porosity', 'forchheimer', 'permeability_x', 'permeability_y', 'permeability_z')


def _validate_porous(vctx, physics_spec, feature_spec, values):
    """Plain-number permeability > 0, porosity in (0, 1], forchheimer >= 0, permeability_x / _y / _z >= 0 (0 = the
    isotropic permeability)."""
    checks = (('permeability', lambda value: value > 0.0, '> 0'),
              ('porosity', lambda value: 0.0 < value <= 1.0, 'in (0, 1]'),
              ('forchheimer', lambda value: value >= 0.0, '>= 0'),
              *((name, lambda value: value >= 0.0, '>= 0 (0 = the isotropic permeability)')
                for name in _POROUS_PARAMS[3:]))
    issues = []
    for name, good, text in checks:
        value = plain_number(values.get(name, 0.0), vctx.parameters)
        if value is not None and not good(value):
            issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                                f'{name} = {value:g} must be {text}'))
    return issues


def _multiphase_issues(vctx, physics_spec, settings_values, path, n_fluids):
    """phase_field: transient only, one fluid material, no turbulence / viscosity model; an initial_phase feature
    without it is an error."""
    settings_values = settings_values or {}
    phase_features = [feature for feature in physics_spec.features
                      if feature.enabled and feature.type == 'initial_phase']
    gravity = [name for name in _GRAVITY_NAMES
               if plain_number(settings_values.get(name, 0.0), vctx.parameters) not in (0.0, None)]
    if settings_values.get('multiphase', 'none') != 'phase_field':
        issues = [Issue('error', feature_path(physics_spec, feature),
                        "an initial phase needs the setting multiphase 'phase_field'") for feature in phase_features]
        if gravity:
            issues.append(Issue('error', path, f"{' / '.join(gravity)} act through the phase field (multiphase "
                                               "'phase_field'); for one fluid add a body_force rho g"))
        return issues
    issues = []
    second_density = plain_number(settings_values.get('second_density', 0.0), vctx.parameters)
    pressure_faces = [feature for feature in physics_spec.features if feature.enabled and feature.type == 'pressure']
    if second_density and pressure_faces:
        issues.append(Issue('error', path, "multiphase 'phase_field' with a second_density takes no pressure faces "
                                           '(close the domain with wall / slip faces); the solver checks the actual '
                                           'density ratio'))
    if _time_mode(vctx, settings_values) != 'transient':
        issues.append(Issue('error', path, "multiphase 'phase_field' needs time_mode 'transient' in a time-dependent "
                                           'study (moving interfaces have no steady march)'))
    closures = [f"{name} '{settings_values.get(name)}'" for name, plain in
                (('turbulence_model', 'none'), ('viscosity_model', 'newtonian'))
                if settings_values.get(name, plain) != plain]
    if closures:
        issues.append(Issue('error', path, f"multiphase 'phase_field' takes no {' / '.join(closures)} (pick one)"))
    issues.extend(mirrored_gravity_issues(vctx, path, gravity))
    if n_fluids > 1:
        issues.append(Issue('error', path, f"multiphase 'phase_field' needs one fluid material (the first fluid; the "
                                           f'second is set by second_viscosity), got {n_fluids}'))
    if not phase_features:
        issues.append(Issue('info', path, "multiphase 'phase_field' without an initial_phase feature: the material "
                                          'fluid fills the domain (no interface)'))
    return issues


def multiphase_arguments(values):
    """FluidPhysics3D keyword arguments of the MULTIPHASE_SETTINGS values."""
    return {name: values[name] for name in ('multiphase', 'surface_tension', 'interface_width', 'phase_mobility',
                                            'contact_angle', 'second_viscosity', 'second_density', *_GRAVITY_NAMES)}


def multiphase_kinematic(settings_values, context, kinematic):
    """The fluid materials' kinematic viscosities plus the second fluid's (second_density, 0 = the material's) of a
    phase field."""
    if settings_values.get('multiphase', 'none') != 'phase_field' or not kinematic:
        return kinematic
    fluids = fluid_materials(context)
    density = plain_number(fluids[0][1].get('rho'), context.parameters) if len(fluids) == 1 else None
    second_density = plain_number(settings_values.get('second_density', 0.0), context.parameters)
    density = second_density if second_density else density
    if not density:
        return kinematic
    return list(kinematic) + [settings_values['second_viscosity'] / density]


def multiphase_memory_items(settings_values, real):
    """(label, bytes per window cell) of the phase field's arrays (real: lattice_real; the step kernel computes the
    per-cell rates; the per-cell rates lattice_memory_3d books from the two kinematic viscosities are not allocated: a
    small over-count)."""
    if settings_values.get('multiphase', 'none') != 'phase_field':
        return ()
    floats = 3 + N_PHASE_DERIVATIVES
    return ((f'phase (2 buffers), wetting-extended phase, phase derivatives ({floats} x {real[0]})',
             floats * real[1]),)


_GNF_NEEDS = {'power_law': ('consistency_index', 'flow_index'), 'carreau': ('carreau_time', 'flow_index'),
              'bingham': ('yield_stress', 'regularisation_time'), 'newtonian': ()}


def _turbulence_issues(vctx, physics_spec, settings_values, path, n_fluids):
    """LES in a steady march resolves no eddies (info); a closure runs in single precision only, a viscosity model takes
    no closure, needs its constants > 0 and one fluid material (errors). Shared with laminar_flow."""
    settings_values = settings_values or {}
    model = settings_values.get('turbulence_model', 'none')
    viscosity_model = settings_values.get('viscosity_model', 'newtonian')
    issues = []
    if model != 'none' and resolved_stepper_precision(vctx.solvers(physics_spec)) == 'double':
        issues.append(Issue('error', path, f"turbulence_model '{model}' runs in single precision only: the closure's "
                                           'own model error (percent) is far above the float32 rounding of the lattice '
                                           "(~1e-5). Assign an explicit_kernels solver of precision 'single' as "
                                           "stepper (or leave the model's default precision at 'auto')"))
    if model == 'k_epsilon' and n_fluids > 1:
        issues.append(Issue('error', path, "turbulence_model 'k_epsilon' needs one fluid material (uniform viscosity "
                                           f'in the wall functions), got {n_fluids}'))
    if model == 'les_smagorinsky' and _time_mode(vctx, settings_values) == 'stationary':
        issues.append(Issue('info', path, "turbulence_model 'les_smagorinsky' in a steady march resolves no eddies: "
                                          'the result is the steady flow of a strain-dependent viscosity, not a '
                                          'time-averaged turbulent flow (run transient in a time-dependent study, or '
                                          "use 'mixing_length' for a RANS mean flow)"))
    if viscosity_model == 'newtonian':
        return issues
    if model != 'none':
        issues.append(Issue('error', path, f"viscosity_model '{viscosity_model}' with turbulence_model '{model}': a "
                                           'generalized Newtonian fluid takes no turbulence closure (pick one)'))
    missing = [name for name in _GNF_NEEDS[viscosity_model] if not settings_values.get(name, 0.0) > 0.0]
    if missing:
        issues.append(Issue('error', path, f"viscosity_model '{viscosity_model}' needs {', '.join(missing)} > 0"))
    if n_fluids > 1:
        issues.append(Issue('error', path, f"viscosity_model '{viscosity_model}' needs one fluid material (its "
                                           'constants are model settings), got '
                                           f'{n_fluids}'))
    return issues


def turbulence_arguments(values):
    """FluidPhysics3D keyword arguments of the TURBULENCE_SETTINGS and VISCOSITY_MODEL_SETTINGS values."""
    return {name: values[name] for name in ('turbulence_model', 'smagorinsky_constant', 'mixing_length_max',
                                            'viscosity_model', 'consistency_index', 'flow_index', 'carreau_time',
                                            'viscosity_infinity', 'yield_stress', 'regularisation_time')}


def turbulence_memory_items(settings_values, real):
    """(label, bytes per window cell) of the local relaxation's arrays (real: lattice_real; the closures run in
    float32 only)."""
    model = settings_values.get('turbulence_model', 'none')
    if model == 'none' and settings_values.get('viscosity_model', 'newtonian') == 'newtonian':
        return ()
    items = ((f'local relaxation rate (turbulence / viscosity model, {real[0]})', real[1]),)
    if model in ('mixing_length', 'k_epsilon'):
        items += (('mixing length^2 (float32)', FLOAT32_BYTES),)
    if model == 'k_epsilon':
        items += (('k, eps (2 buffers each), eddy viscosity, wall-function force (8 x float32)', 8 * FLOAT32_BYTES),)
    return items


# ---- physics factory callbacks ----
def _create_flow(ctx, physics_spec, values):
    flow = FluidPhysics3D(ctx.domain, time_mode=_time_mode(ctx, values), relaxation_time=values['relaxation_time'],
                          tolerance=values['tolerance'], max_steps=values['max_steps'], **turbulence_arguments(values),
                          **multiphase_arguments(values), precision=stepper_precision(ctx.solvers(physics_spec.name)))
    flow.set_mirror_faces(mirror_faces(ctx.spec, physics_spec.name))
    return flow


def _steps_in_time(settings_values):
    return settings_values['time_mode'] == 'transient'


# ---- estimates ----
def face_kinds_3d(spec, physics_spec):
    """{outer face: 'wall' | 'slip' | 'inlet' | 'pressure' | 'periodic'} of the enabled face features (later ones
    win); a face without one is a no-slip wall."""
    kinds = {face: 'wall' for face in FACES_3D}
    for feature in physics_spec.features:
        if not feature.enabled or feature.type not in _FACE_FEATURE_KINDS:
            continue
        try:
            faces = [name for name in expand_entities(spec, feature.selection) if name in FACES_3D]
        except (ValueError, KeyError, TypeError):
            continue
        kinds.update((face, _FACE_FEATURE_KINDS[feature.type]) for face in faces)
    return kinds


def slowest_shear_rate_3d(window_shape, face_kinds) -> float:
    """Decay rate / lattice viscosity [1 / cells^2] of the slowest shear mode the faces allow: the flow-rate mode along
    an axis whose faces leave its flux free (periodic / both pressure), diffusing across the held axes (k = pi / L
    between no-slip / inlet faces, pi / 2L with one), or a circulation (pi / L, pi / 2L, periodic 2 pi / L per axis)."""
    lengths = dict(zip(_AXES, window_shape))

    def faces(axis):
        return face_kinds[f'{axis}_lo'], face_kinds[f'{axis}_hi']
    rates = []
    for along in _AXES:
        if set(faces(along)) not in ({'periodic'}, {'pressure'}):
            continue
        rate = 0.0
        for across in _AXES:
            held = 0 if across == along else sum(kind in ('wall', 'inlet') for kind in faces(across))
            if held:
                rate += (math.pi / (lengths[across] * (2.0 if held == 1 else 1.0))) ** 2
        if rate > 0.0:
            rates.append(rate)
    circulation = 0.0
    for axis in _AXES:
        if set(faces(axis)) == {'periodic'}:
            circulation += (2.0 * math.pi / lengths[axis]) ** 2
            continue
        closed = sum(kind != 'pressure' for kind in faces(axis))
        if closed:
            circulation += (math.pi / (lengths[axis] * (1.0 if closed == 2 else 2.0))) ** 2
    if circulation > 0.0:
        rates.append(circulation)
    return min(rates) if rates else (math.pi / min(window_shape)) ** 2


def march_plan_3d(settings_values, mesh, context, kinematic=None):
    """Lattice sizes of an estimate context: window_shape, dt_lattice [s], the steady march's check intervals, step
    limit and expected steps; None without a fluid with numeric viscosity and density. kinematic: the kinematic
    viscosities that set dt and the slowest decay (default: the fluid materials')."""
    if kinematic is None:
        kinematic = kinematic_viscosities(context, fluid_materials(context))
    if mesh.kind != TENSOR_MESH or not kinematic or mesh.dz_cells is None:
        return None
    dx = _window_dx(mesh)
    offset = settings_values['relaxation_time'] - 0.5
    window_shape = tuple(max(count, 1) for count in mesh.window_axis_cells)
    kinds = face_kinds_3d(context.spec, context.physics_spec)
    periodic_axes = tuple(kinds[f'{axis}_lo'] == 'periodic' for axis in _AXES)
    shear_free = tuple(sum(kinds[f'{axis}_{side}'] in ('slip', 'pressure') for side in ('lo', 'hi')) for axis in _AXES)
    first_interval, largest_interval, max_steps = steady_march_steps(
        window_shape, shear_free, periodic_axes, settings_values['relaxation_time'], min(kinematic) / max(kinematic),
        settings_values['max_steps'])
    mean_lattice_viscosity = offset / 3.0 * (sum(kinematic) / len(kinematic)) / max(kinematic)
    decay_steps = 1.0 / (mean_lattice_viscosity * slowest_shear_rate_3d(window_shape, kinds))
    decay_times = max(math.log(1.0 / min(float(settings_values['tolerance']), 0.5)), 1.0)
    return {'window_shape': window_shape, 'dt_lattice': offset * dx * dx / (3.0 * max(kinematic)),
            'first_interval': first_interval, 'largest_interval': largest_interval, 'max_steps': max_steps,
            'march_steps': march_steps_estimate(decay_steps, decay_times, first_interval, largest_interval,
                                                max_steps)}


_LATTICE = 'lattice 3D'
LATTICE_3D_STEP_ITEM = explicit_step_label(_LATTICE)


# (numpy calls per block of lattice3d.HOST_CELL_BLOCK cells, bytes per cell) of one step of the 3D numpy twins, counted
# from the code (views as calls): lattice3d._pull_host + _macros_host + _collide_host (most passes on (9, m) pairs);
# strain_norm_host + _local_rates_host; porous_macros_host (four Newton passes on (3, m)); multiphase_macros_host +
# phase_field3d (extend, derivatives, advance); rans3d._ke_update_host; _to_physical_3d_host (transient, every step);
# the bytes are those of float32 (double: twice)
_STEP_TWIN = (95, 3600)
_LOCAL_RELAXATION_TWIN = (50, 1200)
_POROUS_TWIN = (70, 1800)
_PHASE_FIELD_TWIN = (150, 2700)
_KE_TWIN = (KE_UPDATE_NUMPY_CALLS, 7000)
_PUBLISH_TWIN = (25, 200)


def _twin_parts(settings_values, physics_spec) -> list:
    """The numpy twins of one lattice step of the settings and features."""
    closure = settings_values.get('turbulence_model', 'none')
    parts = [_STEP_TWIN]
    if closure != 'none' or settings_values.get('viscosity_model', 'newtonian') != 'newtonian':
        parts.append(_LOCAL_RELAXATION_TWIN)
    if any(feature.enabled and feature.type == 'porous_medium' for feature in physics_spec.features):
        parts.append(_POROUS_TWIN)
    if settings_values.get('multiphase', 'none') == 'phase_field':
        parts.append(_PHASE_FIELD_TWIN)
    if closure == 'k_epsilon':
        parts.append(_KE_TWIN)
    return parts


def time_estimate_3d(settings_values, mesh, context, plan=None, launches_per_step=1, marches=1):
    """Lattice steps: transient = one per runner step of dt_lbm (+ the publish launch and one per probe); steady =
    `marches` marches per solve (march_plan_3d). Counted by the physics' lattice_steps; the cpu runs numpy twins."""
    plan = march_plan_3d(settings_values, mesh, context) if plan is None else plan
    if plan is None:
        return TimeEstimate(not_estimated=('no fluid with numeric viscosity and density on a 3D tensor mesh',))
    counter = ('solvers', context.name, 'counters', 'lattice_steps')
    transient = context.time_dependent and settings_values['time_mode'] == 'transient'
    dt_limit = plan['dt_lattice'] if transient else None
    if context.backend == 'cpu':
        parts = _twin_parts(settings_values, context.physics_spec) + ([_PUBLISH_TWIN] if transient else [])
        cells = math.prod(plan['window_shape'])
        step = numpy_twin_step(context, _LATTICE, dt_limit,
                               math.ceil(cells / HOST_CELL_BLOCK) * sum(calls for calls, _ in parts),
                               sum(cell_bytes for _, cell_bytes in parts) * lattice_real(context.solvers)[1]
                               / FLOAT32_BYTES, cells, counter)
    else:
        outputs = 1 + diffusion_probe_count(context.physics_spec) if transient else 0
        step = explicit_step_estimate(context, _LATTICE, dt_limit, launches=launches_per_step + outputs,
                                      counter=counter)
    if transient:
        return step
    solves = marches * context.static_solves()[0]
    return step.with_steps(solves * float(plan['march_steps']), 'guess', steps_limit=solves * plan['max_steps'],
                           measured_by_ticks=False)


def flow_method_3d(settings_values, context, plan, extra_text='') -> SolveMethod:
    """SolveMethod of FluidPhysics3D.step (definition.lattice_flow_method on the D3Q19 lattice: steady march, k-epsilon
    stages, transient / URANS lattice steps, closures, porous media, phase field); no vorticity output in 3D."""
    return lattice_flow_method(settings_values, context, plan, work_label=LATTICE_3D_STEP_ITEM, extra_text=extra_text)


def lattice_memory_3d(settings_values, mesh, context, kinematic, extra_items=(), method_text=''):
    """MemoryEstimate of FluidPhysics3D: full-grid SI fields (8 x float32) plus the window lattice in its dtype
    (lattice_real: 2 x 19 populations, 2 x 3 velocities, deviation, mass density, fluid mask), the steady march's saved
    velocity, per-cell relaxation rates (several / unknown kinematic viscosities), lattice and applied forces (a body
    force or coupling), refresh temporaries in build and run; extra_items: (label, bytes per window cell) of a model's
    own arrays."""
    window_cells = math.prod(mesh.window_axis_cells) if mesh.dz_cells is not None else int(mesh.n_cells)
    stationary = not (context.spec.study.type == TIME_DEPENDENT_STUDY and settings_values['time_mode'] == 'transient')
    fluids = fluid_materials(context)
    physics_spec = context.physics_spec
    body_force = any(feature.enabled and feature.type == 'body_force' for feature in physics_spec.features)
    coupled = any(coupling.enabled and coupling.target == physics_spec.name for coupling in context.spec.couplings)
    per_cell_rates = len(kinematic) < len(fluids) or len(set(kinematic)) > 1
    real_name, real_bytes = lattice_real(context.solvers)
    refresh_bytes = _REFRESH_TEMPORARY_FLOATS * real_bytes * window_cells
    initial = any(feature.enabled and feature.type == 'initial_velocity' for feature in physics_spec.features)
    fields = MemoryEstimate.from_items((('fields u, u_abs, pressure, coupled body forces (8 x float32)',
                                         8 * FLOAT32_BYTES * int(mesh.n_cells)),))
    plan = march_plan_3d(settings_values, mesh, context, kinematic or None)
    lattice = MemoryEstimate.from_items(
        ((f'populations (2 x {N_DIRECTIONS_3D} x {real_name})', 2 * N_DIRECTIONS_3D * real_bytes * window_cells),
         (f'lattice velocity (2 x 3 x {real_name}), deviation, mass density (2 x {real_name}), fluid mask',
          (8 * real_bytes + BOOL_BYTES) * window_cells),
         (f'saved velocity of the steady march (3 x {real_name})', 3 * real_bytes * window_cells if stationary else 0),
         (f'per-cell relaxation rates (2 x {real_name})', 2 * real_bytes * window_cells if per_cell_rates else 0),
         (f'applied body force (3 x {real_name})', 3 * real_bytes * window_cells if body_force else 0),
         (f'per-cell lattice forces (3 x {real_name})',
          3 * real_bytes * window_cells if body_force or coupled else 0),
         *((label, int(bytes_per_cell * window_cells)) for label, bytes_per_cell in extra_items)),
        build_extra=refresh_bytes + (4 * real_bytes * window_cells if initial else 0),
        transient_items=(('fluid lattice refresh',
                          f'lattice refresh temporaries ({_REFRESH_TEMPORARY_FLOATS} x {real_name})', refresh_bytes),),
        methods=() if plan is None else (flow_method_3d(settings_values, context, plan, method_text),))
    return combine((fields, lattice))


def _conformal(context):
    return getattr(context.spec.solver_defaults, 'conformal_boundaries', False) is True


def _memory_estimate(settings_values, mesh, context):
    kinematic = multiphase_kinematic(settings_values, context,
                                     kinematic_viscosities(context, fluid_materials(context)))
    porous = any(feature.enabled and feature.type == 'porous_medium' for feature in context.physics_spec.features)
    real = lattice_real(context.solvers)
    porous_items = (((f'porous medium K_x, K_y, K_z, eps, c_F and lattice D_x, D_y, D_z, E, eps (10 x {real[0]})',
                      10 * real[1]),)
                    if porous else ())
    # the momentum-exchange force of halfway walls builds a wall-row table (int32 per cell) when a derived value reads
    # it (with conformal_boundaries the table is the Bouzidi one: model.boundary_locator's estimate)
    force_table = (not _conformal(context)
                   and any('solid_force' in derived.expression for derived in context.spec.derived_values))
    force_items = (('wall-row table of the solid force (int32, wall rows approximate)', 4),) if force_table else ()
    if any(feature.enabled and feature.type == 'initial_turbulence' for feature in context.physics_spec.features):
        force_items += (('initial k, epsilon until the start (2 x float32)', 2 * FLOAT32_BYTES),)
    if any(coupling.enabled and coupling.type == _LORENTZ_FORCE_COUPLING and coupling.target == context.physics_spec.name
           for coupling in context.spec.couplings):   # MHD: the force moved from the currents' tetrahedra, per axis
        force_items += (('Lorentz force moved from the tetrahedra and its contributor buffers (6 x float32)',
                         6 * FLOAT32_BYTES),)
    return lattice_memory_3d(settings_values, mesh, context, kinematic,
                             extra_items=turbulence_memory_items(settings_values, real)
                             + multiphase_memory_items(settings_values, real) + porous_items + force_items,
                             method_text=(' Solid walls that cut through cells sit at their true position '
                                          '(interpolated bounce-back).' if _conformal(context) else ''))


def _time_estimate(settings_values, mesh, context):
    if settings_values.get('turbulence_model', 'none') == 'k_epsilon':
        if context.spec.study.type == TIME_DEPENDENT_STUDY and settings_values['time_mode'] == 'transient':
            # URANS: the step plus ke_update sub-steps (booked as two; more with a large eddy diffusivity)
            return time_estimate_3d(settings_values, mesh, context, launches_per_step=3)
        # two marches (mixing-length start, k-epsilon; lattice_steps counts both) of two launches per lattice step
        return time_estimate_3d(settings_values, mesh, context, launches_per_step=2, marches=2)
    if settings_values.get('multiphase', 'none') != 'phase_field':
        return time_estimate_3d(settings_values, mesh, context)
    kinematic = multiphase_kinematic(settings_values, context,
                                     kinematic_viscosities(context, fluid_materials(context)))
    plan = march_plan_3d(settings_values, mesh, context, kinematic or None)
    return time_estimate_3d(settings_values, mesh, context, plan=plan, launches_per_step=1 + PHASE_FIELD_LAUNCHES)


# ---- type ----
_SOLID_FORCE_SCALARS = ('solid_force_x', 'solid_force_y', 'solid_force_z')
_SCALARS_HELP = ('solid_force_x, solid_force_y, solid_force_z [N]: momentum-exchange force of the fluid on all interior '
                 'solid cells of the window (the latest lattice step; outer-face walls not included; at the drawn '
                 'walls with conformal_boundaries, else at the halfway walls). With model mirror planes (made by '
                 'another physics, e.g. a heat_fluid symmetry face) the total of the unfolded model, also of solids '
                 'that do not touch a plane (they and their images are separate bodies): the components along a plane '
                 'x 2 per plane, the component normal to a plane 0. Mirror planes on both faces of an axis: x 2 '
                 'for each. Not with a phase field.')


def _scalar_outputs(settings_values, physics_spec):
    """The solid force components (none with a phase field)."""
    return () if settings_values.get('multiphase', 'none') == 'phase_field' else _SOLID_FORCE_SCALARS


_TIME_VALUE_TEXT = ' Stationary flow re-marches to a steady state after each change in t.'
_FACE_ONLY = dict(allow_interior=False, requires_uniform_mesh=True)


def _wall_velocity_param(axis):
    return Param(f'velocity_{axis}', 'float', 0.0, label=f'Wall velocity {axis}', unit='m/s', field_dependent=True,
                 help=f'{axis} component of the velocity of the wall along itself (0 on a face normal to {axis}: a '
                      'non-zero normal component is an error); x, y, z at the face cells. Not a function of t.',
                 tip=f'Speed of the wall along {axis} as it slides along itself; 0 for a fixed wall.')


def _force_param(axis, help_text, tip):
    return Param(f'f_{axis}', 'float', 0.0, label=f'Body force {axis}', unit='N/m^3', field_dependent=True,
                 time_dependent=True, help=help_text + _TIME_VALUE_TEXT, tip=tip)


def _initial_param(name, label, unit, help_text, tip):
    return Param(name, 'float', 0.0, label=label, unit=unit, field_dependent=True, help=help_text, tip=tip)


WALL_FEATURE_3D = FeatureType(
    'wall', 'Wall', 'boundary_condition', 'boundary', **_FACE_ONLY,
    params=tuple(_wall_velocity_param(axis) for axis in _AXES),
    summary='No-slip wall on the selected domain faces, fixed or sliding along itself. Faces without a flow condition '
            'are fixed walls.',
    description='No-slip halfway bounce-back (the wall sits on the face), moving along itself at (velocity_x, '
                'velocity_y, velocity_z). Two boundary features on one face are refused.',
    apply=_apply_wall, validate=_validate_wall)
SLIP_FEATURE_3D = FeatureType(
    'slip_wall', 'Slip wall (symmetry)', 'boundary_condition', 'boundary', **_FACE_ONLY,
    summary='Wall without friction on the selected domain faces: no flow through it, free flow along it.',
    description='Free slip (specular reflection of the populations): zero normal velocity and shear stress. Not a '
                'model mirror plane (results do not unfold), but the face the flow needs on one that another physics '
                'makes (a heat_fluid symmetry face; validation warns).',
    apply=_apply_slip)
INLET_FEATURE_3D = FeatureType(
    'inlet_velocity', 'Velocity inlet', 'boundary_condition', 'boundary', **_FACE_ONLY,
    params=(Param('velocity', 'float', 1e-3, label='Inflow velocity', unit='m/s', field_dependent=True,
                  time_dependent=True,
                  help='Normal velocity into the domain (< 0 outflow) per face cell; x, y, z at the face cells (a '
                       'duct profile is an expression of them).' + _TIME_VALUE_TEXT,
                  tip='Speed of the flow entering through the face.'),),
    summary='Flow entering through the selected domain faces at a given speed.',
    description='Moving-wall bounce-back with the face-normal velocity (solid cells along the face stay solid). '
                'Combine with a pressure face elsewhere.',
    apply=_apply_inlet)
PRESSURE_FEATURE_3D = FeatureType(
    'pressure', 'Pressure', 'boundary_condition', 'boundary', **_FACE_ONLY,
    params=(Param('pressure', 'float', 0.0, label='Pressure', unit='Pa', field_dependent=True, time_dependent=True,
                  help='Gauge pressure (0 at an open outlet); x, y, z at the face cells.' + _TIME_VALUE_TEXT,
                  tip='Pressure on the face, relative to the surroundings; 0 for an open outlet.'),),
    summary='Inlet or outlet at a given pressure on the selected domain faces.',
    description='Anti-bounce-back with the boundary-cell velocity and the TRT shear correction at the link midpoint: '
                'an open inlet or outlet. A model without a pressure face keeps a zero mean pressure.',
    apply=_apply_pressure)
PERIODIC_FEATURE_3D = FeatureType(
    'periodic', 'Periodic pair', 'boundary_condition', 'boundary', min_entities=2, max_entities=2, **_FACE_ONLY,
    summary='Connects two opposite domain faces: flow leaving one re-enters through the other.',
    description="Both faces of one axis (['x_lo', 'x_hi'], ['y_lo', 'y_hi'] or ['z_lo', 'z_hi']); the lattice wraps "
                'around. Drive such a channel with a body_force.',
    apply=_apply_periodic, validate=_validate_periodic)
BODY_FORCE_FEATURE_3D = FeatureType(
    'body_force', 'Body force', 'domain_condition', 'domain',
    params=(_force_param('x', 'Guo forcing; a periodic channel pressure gradient dp/dx is f_x = -dp/dx.',
                         'Force per volume along x pushing the fluid, for example a pressure gradient.'),
            _force_param('y', 'Force density along y.', 'Force per volume along y.'),
            _force_param('z', 'E.g. gravity -rho g = -9.79e3 for water along -z.',
                         'Force per volume along z, for example gravity.')),
    summary='Pushes the fluid in the selected domains with a force per volume, such as gravity or a pressure '
            'gradient.',
    description='Force density on the selected cells (several add; solid cells ignore it), separate from the coupled '
                'slots body_force_x / _y / _z.',
    apply=_apply_body_force)
INITIAL_FEATURE_3D = FeatureType(
    'initial_velocity', 'Initial values', 'domain_condition', 'domain',
    params=(_initial_param('u_x', 'Initial velocity x', 'm/s', 'At the cell centres.', 'Flow velocity along x at the '
                                                                                         'start.'),
            _initial_param('u_y', 'Initial velocity y', 'm/s', 'At the cell centres.', 'Flow velocity along y at the '
                                                                                         'start.'),
            _initial_param('u_z', 'Initial velocity z', 'm/s', 'At the cell centres.', 'Flow velocity along z at the '
                                                                                         'start.'),
            _initial_param('pressure', 'Initial pressure', 'Pa', 'Gauge pressure.',
                           'Pressure at the start, relative to the surroundings.')),
    summary='Starting flow (velocity and pressure) of the selected domains for transient flow.',
    description='The populations of the selected fluid cells start at the equilibrium of (u_x, u_y, u_z, pressure) '
                'instead of rest (a later feature wins its cells); stationary flow starts its first march from it.',
    apply=_apply_initial_velocity)
INITIAL_PHASE_FEATURE_3D = FeatureType(
    'initial_phase', 'Initial phase', 'domain_condition', 'domain',
    params=(Param('phase', 'float', 0.0, label='Phase', unit='1', field_dependent=True,
                  help='phi in [0, 1] at the cell centres: 1 = the fluid material, 0 = the second fluid. A smooth '
                       'start is the equilibrium profile, e.g. a drop of the material of radius R at (x0, y0, z0): '
                       '0.5 + 0.5 * tanh(2 * (R - sqrt((x - x0)**2 + (y - y0)**2 + (z - z0)**2)) / (W * dx)), W = '
                       'interface_width; a sharp start relaxes to it in ~W^2 / M lattice steps. Values outside [0, 1] '
                       'are an error.',
                  tip='Which fluid fills the selected domains at the start: 1 = the fluid material, 0 = the second '
                      'fluid.'),),
    summary='Places the two fluids (multiphase phase field) at the start: the phase of the selected domains.',
    description="Needs the setting multiphase 'phase_field'. Cells outside every initial_phase start with the fluid "
                'material (phase 1); a later feature wins its cells; solid cells hold no phase.',
    apply=_apply_initial_phase)
INITIAL_TURBULENCE_FEATURE_3D = FeatureType(
    'initial_turbulence', 'Initial turbulence', 'domain_condition', 'domain',
    params=(Param('k', 'float', 0.0, label='Turbulent kinetic energy', unit='m^2/s^2', field_dependent=True,
                  help='k >= 0 at the cell centres at the start (e.g. 1.5 (I U)^2 for a turbulence intensity I of a '
                       'speed U).',
                  tip='Turbulent kinetic energy of the selected domains at the start.'),
            Param('epsilon', 'float', 1.0, label='Dissipation rate', unit='m^2/s^3', field_dependent=True,
                  help='epsilon > 0 at the cell centres at the start (e.g. C_mu^0.75 k^1.5 / l for a length scale l, '
                       'C_mu = 0.09); the eddy viscosity starts at C_mu k^2 / epsilon.',
                  tip='Dissipation rate of the turbulent kinetic energy at the start.')),
    summary='Starting turbulence (k and epsilon) of the selected domains for a transient k-epsilon run (URANS).',
    description="Needs turbulence_model 'k_epsilon' with time_mode 'transient' in a time-dependent study, where it is "
                'required. Cells outside every initial_turbulence start at the k and epsilon floors (laminar); a '
                'later feature wins its cells; solid cells hold none. Values in m^2/s^2 and m^2/s^3, converted to '
                'lattice units with the lattice time step (and rescaled when it changes).',
    apply=_apply_initial_turbulence)
POROUS_FEATURE_3D = FeatureType(
    'porous_medium', 'Porous medium', 'domain_condition', 'domain',
    params=(Param('permeability', 'float', 1e-10, label='Permeability', unit='m^2', field_dependent=True,
                  help='Darcy permeability K > 0 per cell (x, y, z at the cell centres): the drag eps mu / K u '
                       '(Kozeny-Carman for a packed bed of spheres of diameter d: K = eps^3 d^2 / (180 (1 - eps)^2)).',
                  tip='How easily the fluid passes through the porous material (sand ~1e-11 m^2, gravel ~1e-8 m^2).'),
            Param('porosity', 'float', 1.0, label='Porosity', unit='1', field_dependent=True,
                  help='Void fraction eps in (0, 1]: scales the drag and body forces and divides the convective '
                       'terms (Guo-Zhao).',
                  tip='Fraction of the volume that is open to the fluid.'),
            Param('forchheimer', 'float', 0.0, label='Forchheimer coefficient', unit='1', field_dependent=True,
                  help='Dimensionless c_F >= 0 of the inertial drag eps c_F rho / sqrt(K) |u| u (Ergun: c_F = 1.75 / '
                       'sqrt(150 eps^3)); 0 = Darcy-Brinkman.',
                  tip='Extra drag at higher flow speeds; 0 for slow (Darcy) flow.'),
            *(Param(f'permeability_{axis}', 'float', 0.0, label=f'Permeability along {axis}', unit='m^2',
                    field_dependent=True,
                    help=f'K_{axis} of a diagonal (anisotropic) permeability with principal axes x, y, z: the Darcy '
                         f'drag along {axis} is eps mu / K_{axis} u_{axis}; 0 = the isotropic permeability. The '
                         'Forchheimer term uses the geometric mean (K_x K_y K_z)^(1/3). No rotated tensor.',
                    tip=f'Permeability for flow along {axis} (layered soil, fibre mats); 0 uses Permeability.')
              for axis in _AXES)),
    summary='Makes the selected domains a porous material (packed bed, foam, filter, soil) the fluid seeps through.',
    description='Brinkman-Darcy-Forchheimer flow by the Guo-Zhao generalized lattice Boltzmann model: the drag eps mu '
                '/ K u + eps c_F rho / sqrt(K) |u| u is solved implicitly in each step (any permeability is stable), '
                'the Brinkman viscosity is the fluid viscosity (mu_eff = mu), the convective term is divided by the '
                'porosity and body forces act as eps G. The velocity output is the superficial (Darcy) velocity; the '
                'pressure output in a porous cell is the Guo-Zhao lattice pressure eps p (p = pore pressure), '
                'continuous across the interface with open fluid. A later feature wins its cells; solid cells stay '
                'solid. With les_smagorinsky / mixing_length: the eddy viscosity adds to the Brinkman viscosity, the '
                'Darcy drag keeps the molecular one (a macroscopic porous turbulence model is not built); with a '
                'viscosity model (power law, Carreau, Bingham): mu_eff of the local shear rate in the Brinkman term '
                'and the Darcy drag eps mu_eff / K u (the previous step\'s mu_eff). Not with k_epsilon (no porous '
                'k / eps source terms) or a phase field. A pressure face on porous '
                'cells prescribes eps p. Anisotropic: permeability_x / _y / _z give a diagonal tensor along the axes '
                '(the implicit velocity takes four Newton passes on |u| when the Forchheimer term is on).',
    apply=_apply_porous_medium, validate=_validate_porous)
PROBE_FEATURE_3D = FeatureType(
    'flow_probe', 'Flow probe', 'probe', 'point', object_kinds=('point',), max_entities=1, result_kind='timeseries',
    params=(Param('component', 'choice', 'u_abs', label='Quantity', choices=tuple(PROBE_QUANTITIES_3D),
                  choice_labels=(('u_abs', 'Flow speed'), ('u_x', 'Velocity x'), ('u_y', 'Velocity y'),
                                 ('u_z', 'Velocity z'), ('pressure', 'Pressure')),
                  help='u_abs = |u|, u_x, u_y, u_z [m/s] or pressure [Pa].',
                  tip='Which flow quantity is recorded.'),),
    summary='Records the flow speed, a velocity component or the pressure at a point.',
    description='The cell containing the point: stationary flow once per steady solve; transient flow after every '
                'runner step.',
    apply=_apply_flow_probe, result=_flow_probe_result, validate=validate_points_inside)
FEATURES_3D = (WALL_FEATURE_3D, SLIP_FEATURE_3D, INLET_FEATURE_3D, PRESSURE_FEATURE_3D, PERIODIC_FEATURE_3D,
               BODY_FORCE_FEATURE_3D, INITIAL_FEATURE_3D, INITIAL_PHASE_FEATURE_3D, POROUS_FEATURE_3D,
               INITIAL_TURBULENCE_FEATURE_3D,
               PROBE_FEATURE_3D)
SLOT_DOCS_3D = {f'body_force_{axis}': ('N/m^3', f'Coupled force density along {axis}, added to the body_force '
                                                'features; replaced by each transfer.') for axis in _AXES}

_FIELD_INFOS = tuple(FluidRenderer3D.field_infos.values())
_STATE_FIELDS = tuple(FluidRenderer3D.field_infos[name] for name in ('u_x', 'u_y', 'u_z', 'u_abs', 'pressure'))

FLUID_FLOW_3D = PhysicsType(
    name=FLUID_3D_TYPE_NAME,
    label='Fluid Flow (3D, lattice Boltzmann)',
    default_instance_name='fluid',
    family='',
    group='fluid',
    dimensions=(3,),
    summary='Slow, smooth 3D flow of liquids and gases through ducts and around obstacles, driven by inlets, '
            'pressures or forces. Materials without viscosity are solid walls.',
    description='3D incompressible flow: D3Q19 lattice Boltzmann (TRT collision with the magic parameter 3/16, He-Luo '
                'incompressible equilibrium, Guo forcing) on the window, which needs a uniform mesh of cubic cells. '
                'Solid cells (no viscosity) are no-slip halfway bounce-back walls (solver_defaults.'
                'conformal_boundaries: linear interpolated (Bouzidi) bounce-back at the drawn walls, located along '
                'each link from the geometry once per fluid-mask change; second order on curved walls, also with '
                'every closure and porous media; outer faces stay halfway); the momentum-exchange force on the '
                'interior solids is the scalar output solid_force_x / _y / _z (not with a phase field; with model '
                'mirror planes that of the unfolded model); unreferenced '
                'outer faces are fixed '
                'no-slip walls. Faces: wall (moving along itself), slip_wall, inlet_velocity (uniform or an '
                'expression of x, y, z), pressure (anti-bounce-back with the TRT shear term at the link midpoint), '
                'periodic pairs on x, y or z; a link leaving through an edge between two faces takes the wall, then '
                'the velocity, then the pressure face, then slip (two slip faces: bounce-back). Valid at lattice Mach '
                '< 0.2. Storage: two population buffers (2 x 19 values) and two velocity buffers per cell, in '
                'float32 (~190 bytes per cell with the macros: 1e7 cells ~2 GB) or float64 (explicit_kernels '
                'precision double: twice that; no turbulence closure; the outputs stay float32); no in-place (AA) '
                'streaming, no half-precision populations, no CUDA step graphs, no numba twin (the cpu backend '
                'runs the far slower numpy twin; small models only). The ring of a PML (another physics) keeps 0 '
                'flow fields. pressure is gauge pressure. Heat: fluid_heat_fluid_velocity carries a heat_fluid '
                '(u_x, u_y, u_z; another 3D tensor mesh by interpolation), heat_flow_buoyancy feeds the '
                'Boussinesq force of heat / heat_fluid T back into body_force_x / _y / _z; no '
                'fluid_heat_convection (lagged source into heat) in 3D. Turbulence '
                '(turbulence_model): les_smagorinsky is LES (constant C_s, cell filter width, no wall damping); '
                'mixing_length is an algebraic zero-equation RANS closure (Prandtl, no van Driest damping, no wall '
                'functions); k_epsilon is the standard two-equation RANS model with equilibrium wall functions on the '
                'wall faces (steady, or transient URANS from an initial_turbulence feature with the k / eps '
                'transport in physical time; walls at rest, no velocity inlets, no wall function on interior '
                'solids); no '
                'k-omega / SST. Both set a per-cell relaxation rate from the '
                'local strain rate in the same lattice step (effective_viscosity output). Non-Newtonian '
                '(viscosity_model, one fluid, no closure with it): power_law (capped at the material viscosity), '
                'carreau, bingham (Papanastasiou-regularised: no rigid plug); no viscoelasticity or thixotropy. Two '
                'immiscible fluids (multiphase phase_field, transient only): conservative Allen-Cahn phase field '
                '(fused kernels) with a velocity-based density-ratio LBM (Fakhari-type: water / air ratios in the '
                'model, TRT collision), surface tension, gravity, a viscosity contrast and a wetting contact angle; no '
                'pressure faces with a density ratio; no VOF / level set, no phase change. Porous media (porous_medium '
                'feature): '
                'Brinkman-Darcy-Forchheimer by the Guo-Zhao generalized model in the step kernel (implicit drag, '
                'superficial velocity, mu_eff = mu, diagonal anisotropic permeability); with les_smagorinsky / '
                'mixing_length the eddy viscosity acts in the Brinkman term only (Darcy drag of the molecular '
                'viscosity), with a viscosity model the Darcy drag and the Brinkman term take the effective viscosity '
                '(lagged one step in the drag); not with k_epsilon (no porous k / eps sources) or a phase field; no '
                'rotated permeability tensor, no local thermal non-equilibrium.',
    settings=_SETTINGS + TURBULENCE_SETTINGS + VISCOSITY_MODEL_SETTINGS + MULTIPHASE_SETTINGS,
    features=FEATURES_3D,
    material_properties=FLUID_MATERIAL_PROPERTIES,
    unset_values=FLUID_UNSET_VALUES,
    material_schema=dict(FLUID_SCHEMA),
    state_fields=_STATE_FIELDS,
    output_fields=_FIELD_INFOS,
    source_slots=SLOT_DOCS_3D,
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY),
    default_study={'type': STATIONARY_STUDY},
    create=_create_flow,
    steps_in_time=_steps_in_time,
    fixed_time_step='the lattice step follows from the cells and the flow speed',
    validate=validate_flow_3d,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    solver_roles={'stepper': STEPPER_ROLE},
    backends=('gpu', 'cpu'),   # core.kernels twins (numpy on the cpu)
    indicator_fields=('u_x', 'u_y', 'u_z'),
    conformal_boundaries=True,
    conformal_dimensions=(3,),
    scalar_outputs=_scalar_outputs,
    scalar_outputs_help=_SCALARS_HELP,
)


def _selftest_cases():
    """The fluid_flow_3d SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests3d import SELFTEST_CASES_3D
    from .selftests3d_turbulence import TURBULENCE_3D_CASES
    from .selftests3d_walls import WALL_3D_CASES
    return SELFTEST_CASES_3D + WALL_3D_CASES + TURBULENCE_3D_CASES


def register(registry):
    """fluid_flow_3d and its selftest loader (called by definition.register)."""
    registry.register_physics(FLUID_FLOW_3D)
    registry.register_selftests(_selftest_cases)
