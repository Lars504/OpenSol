"""Model-layer pieces of the laminar_flow two-fluid phase field (multiphase 'phase_field', solver_phase): its settings,
the initial_phase feature, validation issues, solver arguments and the estimate items; definition.py wires them into
LAMINAR_FLOW (this module never imports definition: it imports this one)."""
from ...core.memory_estimate import FLOAT32_BYTES, FLOAT64_BYTES, MemoryEstimate, window_cell_count
from ...core.mirror import mirror_faces
from ...model.definition_helpers import plain_number, resolved_stepper_precision
from ...model.schema import FeatureType, Issue, Param, feature_path
from .phase_field import (INTERFACE_WIDTH_CONSEQUENCE, MAX_INTERFACE_WIDTH, MAX_MOBILITY, MIN_INTERFACE_WIDTH,
                          N_PHASE_DERIVATIVES, THINNEST_INTERFACE)
from .solver_phase import MULTIPHASE_MODELS

_PHASE_TEXT = " Ignored unless multiphase is 'phase_field'."
GRAVITY_NAMES = ('gravity_x', 'gravity_y')
PHASE_FIELD_SETTINGS = (
    Param('multiphase', 'choice', 'none', label='Two fluids', choices=MULTIPHASE_MODELS,
          choice_labels=(('none', 'One fluid'), ('phase_field', 'Two fluids (phase field)')),
          tip='Two fluids that do not mix, such as water under air (a free surface with gravity), oil and water or '
              'a gas bubble in a liquid, with surface tension between them and a contact angle on the walls.\n\n'
              'The fluid material is the first fluid; the second gets its density and viscosity from these settings. '
              "Place them with 'Initial phase'. Needs a transient run in a time-dependent study.",
          help='phase_field: conservative Allen-Cahn phase field phi (1 = the fluid material, 0 = the second fluid; '
               'tanh profile of width interface_width) advected by the lattice velocity, three fused kernels per '
               'lattice step (wetting extension, isotropic D2Q9 derivatives, conservative face-flux update: sum(phi) '
               'is conserved to rounding in a closed domain). Hydrodynamics: velocity-based phase-field LBM (Fakhari '
               'et al. 2017) with the density rho = phi rho1 + (1 - phi) rho2 and the dynamic viscosity linear in phi '
               'per cell (TRT rates in the step kernel); the force density adds the surface tension mu grad phi (mu = '
               '48 sigma / W phi (phi - 1)(phi - 1/2) - 3 sigma W / 2 lap phi), gravity rho g, the pressure term -p* '
               'c_s^2 grad rho and the viscous term nu (grad u + grad u^T) . grad rho (from the non-equilibrium '
               'stress). Density ratios down to ~1e-3 (water / air) are in the model; spurious currents and the '
               'stability margin grow with the ratio (TRT, not MRT / cumulant: keep relaxation_time near 1 and the '
               'interface 4+ cells wide). Wetting: wall faces and solid cells take the ghost value phi + cos(theta) 4 '
               '/ W phi (1 - phi) (theta = contact_angle through the material fluid; inlet / slip faces: zero '
               'gradient; solids are stair-stepped). Transient only (time_mode transient in a time-dependent study); '
               'one fluid material; no pressure faces (close the domain with wall / slip faces; velocity inlets carry '
               'the edge phase), no conformal_boundaries (interpolated walls), stepper precision single or double '
               '(no half_storage); the cpu backend runs the numpy twins (small models).'),
    Param('surface_tension', 'float', 0.0, label='Surface tension', unit='N/m', min=0.0,
          tip='Surface tension between the two fluids (water / air 0.072 N/m, water / oil ~0.03 N/m).',
          help='sigma per unit z length: the Laplace jump sigma / R across a 2D drop (a cylinder) of radius R.'
               + _PHASE_TEXT),
    Param('interface_width', 'float', 4.0, label='Interface width', unit='cells', min=THINNEST_INTERFACE,
          soft_min=MIN_INTERFACE_WIDTH, soft_max=MAX_INTERFACE_WIDTH, soft_consequence=INTERFACE_WIDTH_CONSEQUENCE,
          tip='Thickness of the smeared interface in cells; 3 to 5 is usual (thinner is sharper but less smooth).',
          help='W of the tanh profile phi = (1 + tanh(2 xi / W)) / 2 [cells]. Drops need radii >> W (errors ~ (W / '
               'R)^2).' + _PHASE_TEXT),
    Param('phase_mobility', 'float', 0.02, label='Phase mobility', unit='1', min=0.0, min_exclusive=True,
          max=MAX_MOBILITY,
          tip='How fast the interface relaxes to its profile (lattice units); 0.01 to 0.1 is usual.',
          help='M of the Allen-Cahn equation in lattice units (dx^2 / dt_lbm); the explicit 2D update needs M <= 1/4. '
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
               'with gravity, buoyant bubbles.' + _PHASE_TEXT),
    Param('gravity_x', 'float', 0.0, label='Gravity x', unit='m/s^2',
          tip='Gravitational acceleration along x acting on both fluids (rho g).',
          help="g_x of the force density rho(phi) g of the phase field; nonzero needs multiphase 'phase_field' (one "
               'fluid: add a body_force rho g).'),
    Param('gravity_y', 'float', 0.0, label='Gravity y', unit='m/s^2',
          tip='Gravitational acceleration along y acting on both fluids (rho g); -9.81 points down along y.',
          help="g_y of the force density rho(phi) g of the phase field; nonzero needs multiphase 'phase_field' (one "
               'fluid: add a body_force rho g).'),
)


def lattice_real(solvers) -> tuple:
    """(dtype name, bytes) of a value on the lattice of the resolved 'stepper' solver (MemoryContext.solvers;
    laminar_flow and fluid_flow_3d): float64 with precision 'double', else float32 (half_storage packs the populations
    only)."""
    double = resolved_stepper_precision(solvers) == 'double'
    return ('float64', FLOAT64_BYTES) if double else ('float32', FLOAT32_BYTES)


def uses_phase_field(settings_values) -> bool:
    """Whether the laminar_flow settings values select the two-fluid phase field."""
    return (settings_values or {}).get('multiphase', 'none') == 'phase_field'


def _apply_initial_phase(ctx, solver, feature_spec, values, selection):
    if not hasattr(solver, 'set_initial_phase'):
        raise ValueError(f"feature '{feature_spec.name}': an initial phase needs the setting multiphase "
                         "'phase_field'")
    mask = ctx.domain_mask(selection.entities)
    solver.set_initial_phase(mask, ctx.eval_field(values['phase'], mask=mask, dtype=solver.dtype))
    return None


def _initial_phase_memory(values, n_selected_cells, mesh, context):
    """Build peak: the window input phase (kept until finalize applies it) and its clipped copy."""
    return MemoryEstimate.from_items((), build_extra=2 * lattice_real(context.solvers)[1] * window_cell_count(mesh))


INITIAL_PHASE_FEATURE = FeatureType(
    'initial_phase', 'Initial phase', 'domain_condition', 'domain',
    params=(Param('phase', 'float', 0.0, label='Phase', unit='1', field_dependent=True,
                  help='phi in [0, 1] at the cell centres: 1 = the fluid material, 0 = the second fluid. A smooth '
                       'start is the equilibrium profile, e.g. a drop of the material of radius R at (x0, y0): 0.5 + '
                       '0.5 * tanh(2 * (R - sqrt((x - x0)**2 + (y - y0)**2)) / (W * dx)), W = interface_width; a '
                       'sharp start relaxes to it in ~W^2 / M lattice steps. Values outside [0, 1] are an error.',
                  tip='Which fluid fills the selected domains at the start: 1 = the fluid material, 0 = the second '
                      'fluid.'),),
    summary='Places the two fluids (multiphase phase field) at the start: the phase of the selected domains.',
    description="Needs the setting multiphase 'phase_field'. Cells outside every initial_phase start with the fluid "
                'material (phase 1); a later feature wins its cells; solid cells hold no phase.',
    apply=_apply_initial_phase, memory_estimate=_initial_phase_memory, memory_estimate_context=True)


def mirrored_gravity_issues(vctx, path, names):
    """Warning for the nonzero gravity settings `names` (gravity_x, ...) normal to a model mirror plane."""
    normal_axes = sorted({face[0] for face in mirror_faces(vctx.spec)} & {name[-1] for name in names})
    if not normal_axes:
        return []
    return [Issue('warning', path, f"gravity along {' / '.join(normal_axes)} is normal to a mirror plane of the model: "
                                   'the even mirror image of the flow feels the opposite gravity there; draw the full '
                                   'model across the plane or keep that component 0')]


def phase_field_issues(vctx, physics_spec, settings_values, path, n_fluids, time_mode):
    """Issues of the multiphase settings: without the phase field an initial_phase feature or gravity is an error;
    with it: transient only (time_mode: definition._time_mode), one fluid material, no pressure faces, no
    conformal_boundaries, no half_storage; gravity normal to a model mirror plane warns; info without initial_phase."""
    settings_values = settings_values or {}
    phase_features = [feature for feature in physics_spec.features
                      if feature.enabled and feature.type == 'initial_phase']
    gravity = {name: plain_number(settings_values.get(name, 0.0), vctx.parameters) for name in GRAVITY_NAMES}
    if not uses_phase_field(settings_values):
        issues = [Issue('error', feature_path(physics_spec, feature),
                        "an initial phase needs the setting multiphase 'phase_field'") for feature in phase_features]
        acting = [name for name, value in gravity.items() if value not in (0.0, None)]
        if acting:
            issues.append(Issue('error', path, f"{' / '.join(acting)} act through the phase field (multiphase "
                                               "'phase_field'); for one fluid add a body_force rho g"))
        return issues
    issues = []
    for feature in physics_spec.features:
        if feature.enabled and feature.type == 'pressure':
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                "multiphase 'phase_field' takes no pressure faces (close the domain with wall / slip "
                                'faces; velocity inlets are allowed)'))
    if time_mode != 'transient':
        issues.append(Issue('error', path, "multiphase 'phase_field' needs time_mode 'transient' in a time-dependent "
                                           'study (moving interfaces have no steady march)'))
    if n_fluids > 1:
        issues.append(Issue('error', path, f"multiphase 'phase_field' needs one fluid material (the first fluid; the "
                                           f'second is set by second_viscosity), got {n_fluids}'))
    if getattr(vctx.spec.solver_defaults, 'conformal_boundaries', False) is True:
        issues.append(Issue('error', path, "multiphase 'phase_field' takes no solver_defaults.conformal_boundaries "
                                           '(interpolated walls have no contact-angle rule): turn it off; solids stay '
                                           'halfway bounce-back walls with the wetting condition'))
    if resolved_stepper_precision(vctx.solvers(physics_spec)) == 'half_storage':
        issues.append(Issue('error', path, "multiphase 'phase_field' runs no half_storage populations: use a stepper "
                                           "solver of precision 'single' or 'double'"))
    issues.extend(mirrored_gravity_issues(vctx, path, [name for name, value in gravity.items()
                                                       if value not in (0.0, None)]))
    if not phase_features:
        issues.append(Issue('info', path, "multiphase 'phase_field' without an initial_phase feature: the material "
                                          'fluid fills the domain (no interface)'))
    return issues


def phase_arguments(values):
    """TwoPhaseFluidPhysics keyword arguments of the PHASE_FIELD_SETTINGS values (multiphase itself picks the class)."""
    return {name: values[name] for name in ('surface_tension', 'interface_width', 'phase_mobility', 'contact_angle',
                                            'second_viscosity', 'second_density', *GRAVITY_NAMES)}


def phase_kinematic(settings_values, context, kinematic, fluids):
    """The fluid materials' kinematic viscosities plus the second fluid's (second_density, 0 = the material's) of a
    phase field (fluids: definition.fluid_materials of the context)."""
    if not uses_phase_field(settings_values) or not kinematic:
        return kinematic
    density = plain_number(fluids[0][1].get('rho'), context.parameters) if len(fluids) == 1 else None
    second_density = plain_number(settings_values.get('second_density', 0.0), context.parameters)
    density = second_density if second_density else density
    if not density:
        return kinematic
    return list(kinematic) + [settings_values['second_viscosity'] / density]


def phase_memory_items(settings_values, window_cells, real):
    """(label, bytes) of the phase field's window arrays (the step kernel computes the per-cell rates); real:
    lattice_real."""
    if not uses_phase_field(settings_values):
        return ()
    floats = 3 + N_PHASE_DERIVATIVES
    return ((f'phase (2 buffers), wetting-extended phase, phase derivatives ({floats} x {real[0]})',
             floats * real[1] * window_cells),)


def phase_method_text(settings_values) -> str:
    """Sentence of the solve method's lattice step for a phase field ('' without one)."""
    if not uses_phase_field(settings_values):
        return ''
    return (' Around each lattice step three more kernels move the two fluids: the phase is extended into the walls '
            'with the contact angle, its gradient and curvature are taken, and after the step it is carried by the '
            'new velocity while its interface keeps a fixed width; the step itself adds the surface tension, gravity '
            'and the density and viscosity of each cell.')
