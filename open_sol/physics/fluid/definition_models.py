"""laminar_flow model settings, the porous_medium feature, their validation, arguments and memory items (the 2D port of
fluid_flow_3d's turbulence closures, generalized Newtonian viscosities and porous media; solver_models.
FluidModelPhysics). Imported by definition.py; definition3d imports definition, so its shared checks are imported
inside the functions here (never at module level)."""
from ...core.memory_estimate import FLOAT32_BYTES
from ...model.definition_helpers import plain_number, resolved_stepper_precision
from ...model.schema import FeatureType, Issue, Param, feature_path
from .definition_phase import uses_phase_field
from .solver3d import TURBULENCE_MODELS, VISCOSITY_MODELS

TURBULENCE_SETTINGS_2D = (
    Param('turbulence_model', 'choice', 'none', label='Turbulence model', choices=tuple(TURBULENCE_MODELS),
          choice_labels=(('none', 'None (laminar)'), ('les_smagorinsky', 'LES: Smagorinsky'),
                         ('mixing_length', 'RANS: mixing length'), ('k_epsilon', 'RANS: k-epsilon')),
          tip='How turbulence smaller than the cells is accounted for.\n\n'
              '- None: the flow is computed as is (laminar flow).\n'
              '- LES (Smagorinsky): a time-dependent run resolves the large eddies; the cells drain the energy of the '
              'smaller ones.\n'
              '- RANS (mixing length): the time-averaged flow of a wall-bounded turbulent flow (channels, boundary '
              'layers) on a coarser mesh.\n'
              '- RANS (k-epsilon): the time-averaged flow with transported turbulence (k, epsilon) and wall '
              'functions, so the first cell may lie in the log layer (y+ 30 to 300); steady runs only.\n\n'
              'A 2D model has no turbulence of its own along z: RANS gives the mean flow of a 2D-in-the-mean flow.',
          help='Eddy viscosity nu_t added to the molecular one per cell and lattice step, from the local strain rate '
               '|S| = sqrt(2 S:S) of the non-equilibrium stress (tau+ = 1/2 + 3 (nu + nu_t) dt / dx^2 in closed form; '
               'TRT magic 3/16 kept per cell; the fluid_flow_3d closures on the D2Q9 lattice). les_smagorinsky: nu_t '
               '= (C_s dx)^2 |S| (cell filter width, constant C_s, no wall damping, no dynamic procedure); 2D LES '
               'has no vortex stretching (an inverse energy cascade): a model of quasi-2D flow only, and a steady '
               'march returns the steady flow of a strain-dependent viscosity. mixing_length: algebraic RANS, nu_t = '
               'l^2 |S|, l = min(0.41 d, mixing_length_max), d the distance to the nearest no-slip surface (solid '
               'cells at their halfway or conformal_boundaries interpolated wall position, wall faces; periodic axes '
               'wrap, slip / symmetry faces mirror, inlet / pressure faces open), no van Driest damping, no wall '
               'functions (resolve the wall). k_epsilon: standard two-equation RANS (C_mu 0.09, C1 1.44, C2 1.92, '
               'sigma_k 1, sigma_eps 1.3, production limited to 20 eps), one fused kernel per lattice step with a '
               'local pseudo time step (time_mode stationary only), nu_t = C_mu k^2 / eps; equilibrium wall functions '
               'on the wall faces (log law kappa 0.41, B 5.2 at y1 = dx / 2, linear law below y+ ~11; the wall shear '
               'is a force in the first cells, the lattice treats those faces as free slip). Interior solid cells '
               '(halfway or interpolated) keep no-slip bounce-back without a wall function; walls at rest only; no '
               'velocity inlets (no inlet turbulence: drive by body forces or pressure faces). The march starts with '
               'the mixing-length closure, then k and eps from its local equilibrium. A molecular tau+ below the usual '
               'limit only warns (the eddy viscosity carries the stability; cells without enough are clamped and '
               'counted). Any model runs in single precision only (stepper precision double and half_storage are '
               'refused: the model error is far above the rounding; cpu: the numpy twin, no numba). No k-omega / SST, '
               'no low-Reynolds damping functions, no realizability limiter.'),
    Param('smagorinsky_constant', 'float', 0.17, label='Smagorinsky constant', unit='1', min=0.0, min_exclusive=True,
          max=1.0,
          tip='Strength of the LES model; 0.1 to 0.2 is usual (0.1 for channel flows, 0.17 for decaying turbulence).',
          help='C_s of les_smagorinsky: nu_t = (C_s dx)^2 |S|; ignored by the other models.'),
    Param('mixing_length_max', 'float', 0.0, label='Largest mixing length', unit='m', min=0.0,
          tip='Upper limit of the mixing length far from walls; 0 for no limit. About 0.09 x the boundary-layer '
              'thickness, or 0.14 x the half-height of a channel.',
          help='Cap of l in mixing_length (and the start of k_epsilon): Escudier 0.09 delta, Nikuradse ~0.14 h at a '
               'channel centre; 0 = no cap. Also the length everywhere when the fluid touches no no-slip surface '
               '(otherwise an error). Ignored by les_smagorinsky.'),
)
_GNF_TEXT = ' Ignored unless viscosity_model is '
VISCOSITY_MODEL_SETTINGS_2D = (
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
               "step's viscosity (exact at a steady state; the fluid_flow_3d models). The material viscosity is the "
               'power-law cap, the Carreau zero-shear mu0 or the Bingham plastic viscosity mu_p and sets dt_lbm '
               '(relaxation_time is tau at that viscosity; a thinning fluid marches slower than the automatic step '
               'limit assumes: set max_steps). power_law: mu = min(K |S|^(n-1), mu_material); carreau: mu = mu_inf + '
               '(mu0 - mu_inf) (1 + (lambda |S|)^2)^((n-1)/2); bingham: Papanastasiou mu = mu_p + tau_y (1 - exp(-m '
               '|S|)) / |S| (no rigid plug: the plug is a fluid of viscosity mu_p + tau_y m). One fluid (uniform '
               'viscosity and density; several fluid materials are an error); no turbulence closure with it; no '
               'thixotropy or viscoelasticity. Viscosities below the lattice limit (tau+ < 0.5 + 1e-3) are clamped '
               'with a warning: a strongly thinning fluid needs a larger relaxation_time. Stepper precision '
               'single or double (no half_storage; cpu: the numpy twin).'),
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
MODEL_SETTING_NAMES = tuple(param.name for param in TURBULENCE_SETTINGS_2D + VISCOSITY_MODEL_SETTINGS_2D)
POROUS_PARAMS_2D = ('permeability', 'porosity', 'forchheimer', 'permeability_x', 'permeability_y')


def _apply_porous_medium(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    solver.add_porous_medium(mask, *(ctx.eval_field(values[name], mask=mask, dtype=solver.dtype)
                                     for name in POROUS_PARAMS_2D))
    return None


def _validate_porous(vctx, physics_spec, feature_spec, values):
    """fluid_flow_3d's plain-number range checks (permeability > 0, porosity in (0, 1], forchheimer and the axis
    permeabilities >= 0)."""
    from .definition3d import _validate_porous as validate_porous_3d   # definition3d imports definition
    return validate_porous_3d(vctx, physics_spec, feature_spec, values)


POROUS_FEATURE_2D = FeatureType(
    'porous_medium', 'Porous medium', 'domain_condition', 'domain',
    params=(Param('permeability', 'float', 1e-10, label='Permeability', unit='m^2', field_dependent=True,
                  help='Darcy permeability K > 0 per cell (x, y at the cell centres): the drag eps mu / K u '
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
                    help=f'K_{axis} of a diagonal (anisotropic) permeability with principal axes x, y: the Darcy '
                         f'drag along {axis} is eps mu / K_{axis} u_{axis}; 0 = the isotropic permeability. The '
                         'Forchheimer term uses the geometric mean sqrt(K_x K_y). No rotated tensor.',
                    tip=f'Permeability for flow along {axis} (layered soil, fibre mats); 0 uses Permeability.')
              for axis in 'xy')),
    summary='Makes the selected domains a porous material (packed bed, foam, filter, soil) the fluid seeps through.',
    description='Brinkman-Darcy-Forchheimer flow by the Guo-Zhao generalized lattice Boltzmann model (as in '
                'fluid_flow_3d): the drag eps mu / K u + eps c_F rho / sqrt(K) |u| u is solved implicitly in each '
                'step (any permeability is stable), the Brinkman viscosity is the fluid viscosity (mu_eff = mu), the '
                'convective term is divided by the porosity and body forces act as eps G. The velocity output is the '
                'superficial (Darcy) velocity; the pressure output in a porous cell is the Guo-Zhao lattice pressure '
                'eps p (p = pore pressure). A later feature wins its cells; solid cells stay solid. Not with a '
                'turbulence closure or a viscosity model; stepper precision single or double (no half_storage). Porous '
                'cells must stay 2 cells away from pressure faces (run-time error: the face rule rebuilds the '
                "neighbour velocity of plain fluid; model_check 'warning' runs it with a local error there); drive a "
                'porous channel by a body force or a velocity inlet, or leave an open gap before the pressure face. '
                'Anisotropic: permeability_x / _y give a diagonal tensor along the axes (four Newton passes '
                'on |u| when the Forchheimer term is on).',
    apply=_apply_porous_medium, validate=_validate_porous)


def uses_models(settings_values, physics_spec) -> bool:
    """Whether the flow needs FluidModelPhysics: a turbulence closure, a viscosity model or an enabled porous_medium."""
    settings_values = settings_values or {}
    return (settings_values.get('turbulence_model', 'none') != 'none'
            or settings_values.get('viscosity_model', 'newtonian') != 'newtonian'
            or any(feature.enabled and feature.type == 'porous_medium' for feature in physics_spec.features))


def model_arguments(values):
    """FluidModelPhysics keyword arguments of the model settings."""
    return {name: values[name] for name in MODEL_SETTING_NAMES}


def model_issues(vctx, physics_spec, settings_values, path, n_fluids):
    """fluid_flow_3d's model checks (closure / viscosity model constants, one fluid, k_epsilon stationary, porous media
    without local relaxation) plus the 2D ones: no multiphase phase_field, no half_storage stepper with a model,
    k_epsilon without velocity inlets or moving walls (plain-number wall velocities)."""
    if not uses_models(settings_values, physics_spec):
        return []
    from .definition3d import _porous_issues, _turbulence_issues   # definition3d imports definition
    issues = list(_turbulence_issues(vctx, physics_spec, settings_values, path, n_fluids))
    issues.extend(_porous_issues(physics_spec, settings_values))
    if uses_phase_field(settings_values):
        issues.append(Issue('error', path, "multiphase 'phase_field' takes no turbulence_model, viscosity_model or "
                                           'porous_medium (the two-fluid step has no local relaxation or porous drag)'))
    if resolved_stepper_precision(vctx.solvers(physics_spec)) == 'half_storage':
        issues.append(Issue('error', path, 'a turbulence closure, viscosity model or porous medium runs the '
                                           "model step without half_storage: use a stepper solver of precision "
                                           "'single' (viscosity models and porous media also 'double')"))
    if (settings_values or {}).get('turbulence_model') == 'k_epsilon':
        for feature in physics_spec.features:
            if not feature.enabled:
                continue
            if feature.type == 'inlet_velocity':
                issues.append(Issue('error', feature_path(physics_spec, feature),
                                    "turbulence_model 'k_epsilon' takes no velocity inlet (no inlet turbulence "
                                    'boundary): drive the flow by a body force or pressure faces'))
            elif feature.type == 'wall':
                speed = plain_number(feature.params.get('tangential_velocity', 0.0), vctx.parameters)
                if speed is not None and speed != 0.0:
                    issues.append(Issue('error', feature_path(physics_spec, feature),
                                        "turbulence_model 'k_epsilon' takes walls at rest only (the wall function "
                                        'assumes a wall at rest)'))
    return issues


def model_memory_items(settings_values, physics_spec, real):
    """(label, bytes per window cell) of FluidModelPhysics' own arrays (prepare / add_porous_medium); real:
    definition_phase.lattice_real (the closures run in float32 only)."""
    settings_values = settings_values or {}
    model = settings_values.get('turbulence_model', 'none')
    items = ()
    if model != 'none' or settings_values.get('viscosity_model', 'newtonian') != 'newtonian':
        items += ((f'local relaxation rate (turbulence / viscosity model, {real[0]})', real[1]),)
    if model in ('mixing_length', 'k_epsilon'):
        items += (('mixing length^2 (float32)', FLOAT32_BYTES),)
    if model == 'k_epsilon':
        items += (('k, eps (2 buffers each), eddy viscosity, velocity z, body and wall-function force (3 each) '
                   '(12 x float32)', 12 * FLOAT32_BYTES),)
    if any(feature.enabled and feature.type == 'porous_medium' for feature in physics_spec.features):
        items += ((f'porous medium K_x, K_y, eps, c_F and lattice D_x, D_y, E, eps (8 x {real[0]})', 8 * real[1]),)
    return items
