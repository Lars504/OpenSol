"""Model-layer pieces of the magnetic_fields_transient and magnetic_fields_transient_3d laminated cores and litz coils
(transient_homogenization.py in the solvers): the laminated_core feature type (the AC type's params plus n_modes),
the litz Params of the coil (the AC winding Params plus the series band and proximity_poles), the validation
(errors: a material on a laminated core / litz coil with a law other than linear B-H, a litz coil with fill_factor !=
1, a bad band; warnings, time-dependent study only: a lamination whose lumped tail the time step resolves, a litz band
that misses 1 / (2 pi time_step) or 1 / (2 pi duration)), the scalar names, help texts and the memory / time items
(the periodic steady state's per-order blocks: definition_periodic). The proximity fit error needs the drawn winding
area: the solver reports it at finalize (finalize_warnings). Imported by definition_transient.py and
definition_transient3d.py (three_d: the 3D texts, normals and the litz axial series); no solver imports."""
import math
from dataclasses import replace

from ...core import time_estimate as te
from ...core.constants import MU0
from ...core.memory_estimate import FLOAT64_BYTES, INT64_BYTES
from ...fem.diffusion import painted_fraction
from ...model.definition_helpers import (build_refusal_issues, evaluates_to, numpy_calls, plain_number,
                                         spec_merged_materials)
from ...model.schema import Issue, Param, feature_path
from .definition_homogenization import laminated_core_feature, litz_coil_params
from .foster_series import MAX_POLES
from .magnet_law import MAGNET_COERCIVITY
from .materials import BH_CURVE_PROPERTY, NEAR_VACUUM, REMANENCE_3D_ARRAYS, SATURATION_ARRAY
from .transient_homogenization import (DEFAULT_LAMINATION_MODES, DEFAULT_LITZ_F_MAX, DEFAULT_LITZ_F_MIN,
                                       DEFAULT_PROXIMITY_POLES, MAX_LAMINATION_MODES, MAX_SKIN_TERMS, SKIN_POLE_REACH)

LAMINATION_FEATURE = 'laminated_core'
_LITZ = (('winding', ('litz',)),)

_LAMINATION_DESCRIPTION = (
    'Triangle mesh only. The selected domains hold a lamination stack of the material\'s mu_dc (isotropic, linear: '
    'the sheet permeability mu_s) and sigma_dc > 0 (the sheet conductivity), sheet thickness d and stacking factor F, '
    'in time: the exact in-plane permeability of magnetic_fields_ac, mu_in(s) = F mu_s tanh(x) / x + 1 - F (x^2 = s '
    'tau, tau = mu0 mu_s sigma d^2 / 4), is expanded in its exact series of sheet modes, sum_k 2 F mu_s / (q_k^2 + s '
    'tau), q_k = (k - 1/2) pi: modes 1..n_modes kept exactly, the rest lumped into one more branch with their exact '
    'dc share and first moment (so the static stack permeability F mu_s + 1 - F and the low-frequency classical loss '
    'sigma d^2 / 12 (dB/dt)^2 per sheet volume are exact for every n_modes; n_modes 0 is the classical model). One '
    'auxiliary flux state per mode, in-plane component and rule point, eliminated each step (the operator depends on '
    'the step length only: a linear model keeps its factor). Across the sheets mu_n = 1 / (F / mu_s + 1 - F), static. '
    "The normal: 'out_of_plane' both in-plane components dispersive; 'x' / 'y' (axisymmetric r / z) that component "
    'mu_n, the other dispersive. The region carries no bulk eddy current (each sheet\'s net current is zero): the '
    'sheet loss is the auxiliary states\' dissipation, scalar <feature>_loss [W] at the latest step, summed in '
    'homogenized_loss_energy (a term of energy_balance_error), in the q_eddy field and the heat of '
    'magnetic_transient_heat_loss. Refused: saturating or hysteretic materials (saturation_polarization, bh_curve, '
    'ja_ms), magnet_coercivity or a remanence in its elements, overlaps with coils, solid conductors, '
    'superconductors, an impedance_boundary conductor or another laminated core, and the moving band annulus. The '
    'lumped tail approximates the modes above n_modes: a warning when the time step resolves them (raise n_modes). '
    'In a periodic_steady_state study (harmonic balance) the exact mu_in(j omega) of magnetic_fields_ac per harmonic '
    'instead (n_modes unused); <feature>_loss its period mean.')
_LAMINATION_DESCRIPTION_3D = (
    'Tetrahedron mesh only. The selected domains hold a lamination stack of the material\'s mu_dc and sigma_dc > 0 '
    '(isotropic, linear: the sheet permeability mu_s and conductivity), sheet thickness d and stacking factor F, '
    "normal 'x' / 'y' / 'z', in time: along both in-plane axes the exact mu_in(s) = F mu_s tanh(x) / x + 1 - F (x^2 = "
    's tau, tau = mu0 mu_s sigma d^2 / 4) of magnetic_fields_ac_3d, expanded in its exact series of sheet modes, sum_k '
    '2 F mu_s / (q_k^2 + s tau), q_k = (k - 1/2) pi: modes 1..n_modes kept exactly, the rest lumped into one more '
    'branch with their exact dc share and first moment (so the static stack permeability F mu_s + 1 - F and the '
    'low-frequency classical loss sigma d^2 / 12 (dB/dt)^2 per sheet volume are exact for every n_modes; n_modes 0 is '
    'the classical model). Along the normal mu_n = 1 / (F / mu_s + 1 - F), static. One auxiliary flux state per '
    'mode, in-plane axis and rule point (1 per element on linear, 4 on quadratic elements), eliminated each step (the '
    'operator depends on the step length only: a linear model keeps its factor). The region carries no bulk eddy '
    'current (each sheet\'s net current is zero): the sheet loss is the auxiliary states\' dissipation, scalar '
    '<feature>_loss [W] at the latest step, summed in homogenized_loss_energy (a term of energy_balance_error), in '
    'the q_eddy field and the heat of the heat-loss coupling. Refused: saturating or hysteretic materials '
    '(saturation_polarization, bh_curve, ja_ms), magnet_coercivity or a remanence in its elements, anisotropic mu_dc '
    'or sigma_dc, overlaps with coils, solid or moving conductors, an impedance_boundary conductor, the '
    'infinite-element layer or another laminated core, elements touching a sliding surface or the insulation faces '
    'that hold an external field, and a normal across the axis of a sector (rotation) periodic condition (this one '
    "runs with the solver setting model_check 'warning': each copy's sheets turn with it). The lumped "
    'tail approximates the modes above n_modes: a warning when the time step resolves them (raise n_modes).')
_LITZ_HELP = (
    "'uniform': resistance from fill_factor at DC; 'litz': round strands homogenized in time "
    '(transient_homogenization.py): the proximity effect through the bundle reluctivity nu(s) = nu0 (1 - phi beta) / '
    '(1 + phi beta) (Maxwell Garnett of the strands, beta = J2 / J0 of the strand; proximity_poles 0: its low-order '
    'model H = nu0 B + (phi sigma a^2 / 4) dB/dt, the classical proximity loss, valid while the strand radius a is '
    'small against the skin depth; >= 1: a passive Foster fit over [litz_f_min, litz_f_max]), auxiliary states per '
    'rule point; the skin effect and the strands\' local field as an RL ladder in the coil voltage (the exact strand '
    'modes below SKIN_POLE_REACH x litz_f_max, the rest by its exact low-frequency inductance). The fill factor phi '
    'follows turns x strands x pi d^2 / 4 / area (leave fill_factor at 1). Needs mu_dc = 1 (up to 1e-3 off it runs '
    'as 1, with a warning) and one sigma_dc > 0 (the strand metal) on the winding.')
_LITZ_PARAMS = (
    *(replace(param, visible_if=() if param.name == 'winding' else _LITZ,
              help=_LITZ_HELP if param.name == 'winding' else param.help)
      for param in litz_coil_params()),
    Param('litz_f_min', 'float', DEFAULT_LITZ_F_MIN, label='Litz band: lowest frequency', unit='Hz', min=0.0,
          min_exclusive=True, visible_if=_LITZ,
          help='Lower end of the band of the proximity fit (proximity_poles >= 1) and of its reported error.',
          tip='Slowest field change the litz model must be accurate for.'),
    Param('litz_f_max', 'float', DEFAULT_LITZ_F_MAX, label='Litz band: highest frequency', unit='Hz', min=0.0,
          min_exclusive=True, visible_if=_LITZ,
          help='Upper end of the band of the proximity fit and its error; the skin ladder keeps the strand modes '
               f'below {SKIN_POLE_REACH:g} x this. Cover 1 / (2 pi time_step).',
          tip='Fastest field change the litz model must be accurate for.'),
    Param('proximity_poles', 'int', DEFAULT_PROXIMITY_POLES, label='Proximity fit branches', unit='1', min=0,
          max=MAX_POLES, visible_if=_LITZ,
          help='0: the low-order proximity model (no auxiliary state; exact to first order in frequency); >= 1: Foster '
               'branches of the passive fit of the bundle reluctivity over the band (one auxiliary state each per '
               'rule point and in-plane component). Its max relative error over the band (on the dispersive part) '
               'is warned at the build above 1 %.',
          tip='0 for strands much thinner than the skin depth; more for higher frequencies.'),
)


def _apply_lamination(ctx, solver, feature_spec, values, selection):
    return solver.add_lamination(feature_spec.name, ctx.domain_mask(selection.entities), values['normal'],
                                 values['stacking_factor'], values['thickness'], n_modes=values['n_modes'])


def transient_laminated_core_feature(grids, three_d=False):
    """The laminated_core of magnetic_fields_transient (three_d: _3d, normals x / y / z): the AC feature's params plus
    n_modes, its own apply."""
    base = laminated_core_feature(grids, three_d=three_d)
    return replace(base, params=base.params + (
        Param('n_modes', 'int', DEFAULT_LAMINATION_MODES, label='Exact sheet modes', unit='1', min=0,
              max=MAX_LAMINATION_MODES,
              help='Sheet eddy-current modes kept exactly (one auxiliary state each per rule point and dispersive '
                   'component); the rest is one lumped branch with their exact dc share and first moment. 0: the '
                   'classical lamination model (one branch).',
              tip='More modes resolve faster field changes inside the sheets.'),),
        summary='Homogenizes a stack of thin conducting sheets in time: auxiliary flux states carry the sheet '
                'eddy currents and their loss; no bulk eddy current.',
        description=_LAMINATION_DESCRIPTION_3D if three_d else _LAMINATION_DESCRIPTION, apply=_apply_lamination)


LITZ_COIL_PARAMS = _LITZ_PARAMS
LITZ_COIL_DESCRIPTION = (
    " A winding 'litz' (round strands, transient_homogenization.py) adds the proximity loss in the winding (the "
    "bundle's dispersive reluctivity: low-order or fitted; scalar <feature>_proximity_loss [W], in "
    'homogenized_loss_energy, q_eddy and the heat port) and the skin effect to the voltage (an RL ladder: voltage = R_dc '
    'z(d/dt) I + d(flux linkage)/dt, the ladder a series impedance of an external circuit; scalar <feature>_ohmic_loss '
    '[W] = R_dc (I^2 + the ladder branches); not in the energy balance or the heat, as R_dc I^2). Exact: the strand '
    'internal impedance modes kept and the low-frequency limits (R_dc, the proximity loss phi sigma a^2 omega^2 B^2 / '
    '8 per volume); approximated: the strand modes above the band by their inductance, the proximity response by the '
    'fit (error reported) or by its low-order term. resistance in the result is R_dc. In a periodic_steady_state '
    'study (harmonic balance) both are the exact frequency-domain models of magnetic_fields_ac per harmonic (the '
    'proximity permeability, the strand skin impedance R_dc z(j omega_k) in the voltage and an external circuit\'s '
    'series term; the band and proximity_poles unused, but the band still sizes the skin ladder at the build), '
    '_proximity_loss and _ohmic_loss their period means.')
LITZ_COIL_DESCRIPTION_3D = (
    " A winding 'litz' (round strands, transient_homogenization.py) adds the proximity loss in the winding (the "
    "bundle's dispersive reluctivity across the strands, low-order or fitted, and the exact axial series along them, "
    'the strand direction d = curl T / |curl T| per element: nu_t (I - d d^T) + nu_a d d^T as magnetic_fields_ac_3d; '
    'scalar <feature>_proximity_loss [W], in homogenized_loss_energy, q_eddy and the heat port) and the skin effect '
    'to the voltage (an RL ladder: voltage = R_dc z(d/dt) I + d(flux linkage)/dt, inside the voltage drive and an '
    "external circuit's series impedance; scalar <feature>_ohmic_loss [W] = R_dc (I^2 + the ladder branches); not in "
    'the energy balance or the heat, as R_dc I^2). The fill factor follows from the mean winding cross-section turns '
    'V / int |curl T| dV. Exact: the strand internal impedance modes kept and the low-frequency limits (R_dc, the '
    'proximity loss phi sigma a^2 omega^2 B^2 / 8 per volume); approximated: the strand modes above the band by their '
    'inductance, the proximity response by the fit (error reported) or by its low-order term. resistance in the '
    'result is R_dc. Refused beside a periodic / sector condition (the strand directions need not repeat; the '
    "solver setting model_check 'warning' runs it with the strands repeating under the periodic map).")
HOMOGENIZATION_SCALARS_HELP = (
    'per enabled laminated_core <feature>_loss [W] (sheet eddy-current loss at the latest step), per litz coil '
    '<coil>_proximity_loss and <coil>_ohmic_loss [W], and homogenized_loss_energy [J] (the cumulative laminated-core '
    'and proximity loss, a term of energy_balance_error; periodic_steady_state: the period means and the loss per '
    'period)')


def _enabled_cores(physics_spec) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == LAMINATION_FEATURE]


def _enabled_litz(physics_spec) -> list:
    return [feature for feature in physics_spec.features
            if feature.enabled and feature.type == 'coil' and feature.params.get('winding', 'uniform') == 'litz']


def homogenization_scalar_names(physics_spec) -> list:
    """<feature>_loss per laminated core, <coil>_proximity_loss / _ohmic_loss per litz coil, homogenized_loss_energy."""
    names = [f'{feature.name}_loss' for feature in _enabled_cores(physics_spec)]
    for feature in _enabled_litz(physics_spec):
        names += [f'{feature.name}_proximity_loss', f'{feature.name}_ohmic_loss']
    return names + ['homogenized_loss_energy'] if names else names


def _materials_on(spec, feature) -> list:
    """(material, merged properties) of the spec materials whose selection shares an object with the feature's, else
    those selecting 'all' (a material the merge refuses is left out: reported at the material)."""
    from ...model.geometry import expand_entities
    try:
        entities = set(expand_entities(spec, feature.selection))
    except (ValueError, TypeError):   # reported by the selection checks
        return []
    found, everywhere = [], []
    for material, properties, _ in spec_merged_materials(spec):
        if properties is None or not material.selection:
            continue
        try:
            selected = set(expand_entities(spec, material.selection))
        except (ValueError, TypeError):
            continue
        if selected & entities:
            found.append((material, properties))
        elif 'all' in selected or 'all' in entities:
            everywhere.append((material, properties))
    return found or everywhere


def feature_painted_elements(spec, mesh, feature) -> float:
    """Elements of an element-mesh estimate that the materials on a domain feature's objects paint (painted_fraction
    of _materials_on x the elements: an upper bound; 0 when no material selects them)."""
    names = [material.name for material, _ in _materials_on(spec, feature)]
    return painted_fraction(mesh, names) * float(mesh.n_elements) if names else 0.0


def _nonzero(properties, name, parameters) -> bool:
    return evaluates_to(properties.get(name), parameters, lambda value: value != 0.0)


def _law_problems(properties, parameters) -> list:
    """The non-linear / remanent laws a material sets (field-dependent values count)."""
    problems = []
    if properties.get(BH_CURVE_PROPERTY) is not None or evaluates_to(properties.get(SATURATION_ARRAY), parameters,
                                                                     lambda value: value > 0.0):
        problems.append('a saturating curve (saturation_polarization / bh_curve)')
    if _nonzero(properties, 'ja_ms', parameters):
        problems.append('Jiles-Atherton hysteresis (ja_ms)')
    if evaluates_to(properties.get(MAGNET_COERCIVITY), parameters, lambda value: value > 0.0):
        problems.append(MAGNET_COERCIVITY)
    if any(_nonzero(properties, name, parameters) for name in REMANENCE_3D_ARRAYS):
        problems.append('a remanence')
    return problems


def _axis_value(properties, names, parameters):
    """First resolvable number of the property names (e.g. mu_dc_xx then mu_dc), else None."""
    for name in names:
        if properties.get(name) is not None:
            value = plain_number(properties.get(name), parameters)
            return value if value is not None and math.isfinite(value) else None
    return None


def homogenization_issues(vctx, physics_spec, settings_values, periodic) -> list:
    """Errors: the materials of laminated cores / litz coils with non-linear or remanent laws, a litz coil's mu_dc off
    1 by more than NEAR_VACUUM (overridable) or fill_factor != 1, a lamination without sigma_dc > 0, a litz band with
    f_min >= f_max. Warnings (not in a periodic_steady_state study, periodic: the harmonic balance takes the exact
    frequency-domain laws, no series): the time step resolves a lamination's lumped tail (time_step < tau /
    q_(N+1)^2), a litz band that misses 1 / (2 pi time_step) (f_max below) or 1 / (2 pi duration) (f_min above)."""
    cores, litz = _enabled_cores(physics_spec), _enabled_litz(physics_spec)
    if not (cores or litz):
        return []
    parameters = vctx.parameters
    issues = []
    time_step = duration = None   # periodic: no time-domain series to warn about
    if not periodic:
        time_step = plain_number((settings_values or {}).get('time_step'), parameters)
        time_step = time_step if time_step and time_step > 0.0 else None
        study = getattr(vctx.spec, 'study', None)
        duration = plain_number(((getattr(study, 'settings', None) or {}).get('duration')), parameters)
    for feature in cores + litz:
        path = feature_path(physics_spec, feature)
        lamination = feature.type == LAMINATION_FEATURE
        what = 'a laminated core' if lamination else 'a litz winding'
        for material, properties in _materials_on(vctx.spec, feature):
            problems = _law_problems(properties, parameters)
            if problems:
                issues.append(Issue('error', path, f"material '{material.name}' on {what} sets "
                                                   f"{', '.join(problems)}: the homogenized law is linear in B (no "
                                                   'saturation, hysteresis or remanence there)'))
            mu = _axis_value(properties, ('mu_dc_xx', 'mu_dc'), parameters)
            sigma = _axis_value(properties, ('sigma_dc_xx', 'sigma_dc'), parameters)
            if sigma is None and all(properties.get(name) is None for name in ('sigma_dc_xx', 'sigma_dc')):
                sigma = 0.0   # unset: the schema default
            if lamination:
                if sigma is not None and not sigma > 0.0:
                    issues.append(Issue('error', path, f"material '{material.name}' has no sigma_dc > 0: the sheets "
                                                       'carry no eddy current (use an anisotropic mu_dc instead)'))
                elif None not in (mu, sigma, time_step) and mu > 0.0:
                    issues.extend(_tail_issues(path, feature, mu, sigma, time_step, parameters))
            else:
                if mu is not None and abs(mu - 1.0) > NEAR_VACUUM:   # (a smaller one: the build warns)
                    issues.extend(build_refusal_issues(
                        vctx.spec, path, f"material '{material.name}' has mu_dc = {mu:g}: a litz winding must be "
                                         'non-magnetic (mu_dc = 1, the strands sit in vacuum)'))
                if sigma is not None and not sigma > 0.0:
                    issues.append(Issue('error', path, f"material '{material.name}' has no sigma_dc > 0: a litz "
                                                       'winding needs the strand conductivity'))
        if not lamination:
            issues.extend(_litz_issues(path, feature, time_step, duration, parameters))
    return issues


def _tail_issues(path, feature, mu, sigma, time_step, parameters) -> list:
    """Warning when time_step < tau / q_(N+1)^2: the step resolves the first lumped mode (the tail is one relaxation
    matching their dc share and first moment, exact only for field changes slower than it)."""
    thickness = plain_number(feature.params.get('thickness', 0.35e-3), parameters)
    modes = plain_number(feature.params.get('n_modes', DEFAULT_LAMINATION_MODES), parameters)
    if thickness is None or modes is None or not thickness > 0.0:
        return []
    tau = MU0 * mu * sigma * thickness ** 2 / 4.0
    first_lumped = tau / ((int(modes) + 0.5) * math.pi) ** 2
    if time_step >= first_lumped:
        return []
    needed = int(math.ceil(math.sqrt(tau / time_step) / math.pi - 0.5))   # q_(N+1)^2 >= tau / time_step
    advice = (f'raise n_modes to {needed}' if needed <= MAX_LAMINATION_MODES else
              f'the sheets need more than {MAX_LAMINATION_MODES} modes at this step: mesh them, or lengthen the step')
    return [Issue('warning', path, f'time_step {time_step:.3g} s resolves the lumped sheet modes (mode {int(modes) + 1} '
                                   f'decays in {first_lumped:.3g} s, tau = {tau:.3g} s): their one-branch tail is '
                                   f'exact only for slower field changes; {advice}')]


def _litz_issues(path, feature, time_step, duration, parameters) -> list:
    issues = []
    fill = plain_number(feature.params.get('fill_factor', 1.0), parameters)
    if fill is not None and fill != 1.0:
        issues.append(Issue('error', path, 'a litz winding computes its fill factor from turns, strands and the strand '
                                           f'diameter: leave fill_factor at 1 (got {fill:g})'))
    f_min = plain_number(feature.params.get('litz_f_min', DEFAULT_LITZ_F_MIN), parameters)
    f_max = plain_number(feature.params.get('litz_f_max', DEFAULT_LITZ_F_MAX), parameters)
    if f_min is None or f_max is None:
        return issues
    if not 0.0 < f_min < f_max:
        return issues + [Issue('error', path, f'the litz band needs 0 < litz_f_min < litz_f_max, got {f_min:g} Hz, '
                                              f'{f_max:g} Hz')]
    if time_step is not None and f_max < 1.0 / (2.0 * math.pi * time_step):
        issues.append(Issue('warning', path, f'litz_f_max = {f_max:g} Hz lies below the step frequency 1 / (2 pi '
                                             f'time_step) = {1.0 / (2.0 * math.pi * time_step):.3g} Hz: the proximity '
                                             'fit and the kept skin modes do not reach the fastest field changes; '
                                             'raise litz_f_max'))
    poles = plain_number(feature.params.get('proximity_poles', DEFAULT_PROXIMITY_POLES), parameters)
    if poles and duration and duration > 0.0 and f_min > 1.0 / (2.0 * math.pi * duration):
        issues.append(Issue('warning', path, f'litz_f_min = {f_min:g} Hz lies above 1 / (2 pi duration) = '
                                             f'{1.0 / (2.0 * math.pi * duration):.3g} Hz: the slow end of the run '
                                             'meets the proximity fit below its band; lower litz_f_min'))
    return issues


# memory and time per dispersive element (counted from transient_homogenization and its solver hooks; uncalibrated)
_BRANCH_VALUES = 8        # float64 per branch, component and rule point: states now / previous, the trial states of
                          # the live evaluations (3), the branch history, state rates and a temporary
_POINT_VALUES = 10        # float64 per rule point: the flux history (2), the field offset (2), B / H gathers (4), the
                          # energy and loss densities
_ELEMENT_VALUES = 34      # float64 per element: Gram blocks (2 x 9), step blocks (9), static and step reluctivity (2 +
                          # 2), weights, loss, measure share
_LAMINATION_BRANCH_VALUES = 2   # per element and branch: the lamination series' residue and pole
_BYTES_PER_BRANCH = 160   # per evaluation, branch, component and point: states, stored energy, loss rate (numpy passes)
_BYTES_PER_POINT = 120    # per evaluation and point: the affine H, the scatter of the offset load
_NUMPY_CALLS = 40         # per region and evaluation


def _axial_branches(feature, materials, parameters) -> float:
    """Branches of a 3D litz winding's axial series (transient_homogenization.litz_axial_series): the strand modes
    j_0m^2 / T <= SKIN_POLE_REACH x 2 pi f_max (j_0m ~ (m - 1/4) pi, T = mu0 sigma a^2) plus the lumped tail; the
    largest count when sigma_dc or the strand diameter is not a plain number."""
    diameter = plain_number(feature.params.get('strand_diameter', 0.1e-3), parameters)
    f_max = plain_number(feature.params.get('litz_f_max', DEFAULT_LITZ_F_MAX), parameters)
    sigmas = [_axis_value(properties, ('sigma_dc_xx', 'sigma_dc'), parameters) for _, properties in materials]
    if not (diameter and f_max and sigmas and all(sigma and sigma > 0.0 for sigma in sigmas)):
        return float(MAX_SKIN_TERMS)
    reach = math.sqrt(SKIN_POLE_REACH * 2.0 * math.pi * f_max * MU0 * max(sigmas) * (0.5 * diameter) ** 2)
    return float(min(MAX_SKIN_TERMS, max(0, int(reach / math.pi + 0.25))) + 1)


def _regions(context, mesh, rule, three_d=False) -> list:
    """[(elements, rule points, dispersive components, branches, is a lamination, extra branch values per point)] of
    the enabled laminated cores and litz coils (rule: points per element; element counts: the share the materials on
    their objects paint, an upper bound; three_d: lamination 2 in-plane axes, a litz winding's axial series in the
    extra values)."""
    parameters = context.parameters
    out = []
    for feature in _enabled_cores(context.physics_spec) + _enabled_litz(context.physics_spec):
        materials = _materials_on(context.spec, feature)
        elements = feature_painted_elements(context.spec, mesh, feature)
        extra = 0.0
        if feature.type == LAMINATION_FEATURE:
            modes = plain_number(feature.params.get('n_modes', DEFAULT_LAMINATION_MODES), parameters)
            components = 2.0 if three_d or feature.params.get('normal', 'out_of_plane') == 'out_of_plane' else 1.0
            branches = float(int(modes if modes is not None else DEFAULT_LAMINATION_MODES) + 1)
        else:
            poles = plain_number(feature.params.get('proximity_poles', DEFAULT_PROXIMITY_POLES), parameters)
            components, branches = 2.0, float(int(poles or 0))
            if three_d:
                extra = _axial_branches(feature, materials, parameters)
        out.append((elements, elements * rule, components, branches, feature.type == LAMINATION_FEATURE, extra))
    return out


def homogenized_elements(context, mesh) -> float:
    """Elements of the enabled laminated cores and litz coils (an upper bound, as _regions): the harmonic balance's
    per-order blocks (definition_periodic.periodic_memory_items)."""
    return float(sum(region[0] for region in _regions(context, mesh, 1)))


def homogenization_memory_items(context, mesh, rule, three_d=False) -> tuple:
    """Host items of the auxiliary states and element data of the laminated cores and litz coils (rule: points per
    element; three_d: magnetic_fields_transient_3d); () without any."""
    regions = _regions(context, mesh, rule, three_d)
    if not regions:
        return ()
    states = sum(_BRANCH_VALUES * points * (components * branches + extra)
                 for _, points, components, branches, _, extra in regions)
    data = sum(_POINT_VALUES * points + _ELEMENT_VALUES * elements
               + (_LAMINATION_BRANCH_VALUES * elements * branches if lamination else 0.0)
               for elements, points, _, branches, lamination, _ in regions)
    return (('laminated cores / litz windings: auxiliary branch states (host float64, uncalibrated)',
             int(FLOAT64_BYTES * states)),
            ('laminated cores / litz windings: element data and positions (host)',
             int(FLOAT64_BYTES * data + INT64_BYTES * sum(region[0] for region in regions))))


def homogenization_time_items(context, mesh, rule, evaluations, evaluations_kind, three_d=False) -> list:
    """Per step: the dispersive regions' constitutive work per evaluation (states, energy, loss), their step context
    and commit (one evaluation's worth more); [] without any."""
    regions = _regions(context, mesh, rule, three_d)
    if not regions:
        return []
    per_evaluation = sum(_BYTES_PER_BRANCH * points * (components * max(branches, 1.0) + extra)
                         + _BYTES_PER_POINT * points for _, points, components, branches, _, extra in regions)
    return [te.TimeItem('laminated cores and litz windings: auxiliary states', 'evaluation', evaluations + 1.0,
                        evaluations_kind, (te.HostStream(per_evaluation), numpy_calls(_NUMPY_CALLS * len(regions))),
                        per_step=True)]
