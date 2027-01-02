"""Model-layer vocabulary of the ferroelectric hysteresis of electric_currents_transient (ferroelectric.py,
ferroelectric_vector.py): its material Params (ferro_ps, ferro_a, ferro_k, ferro_c, ferro_alpha), the physics setting
ferroelectric_model, the material validation, the refusal on the other electric types and the estimate counts
(hysteretic elements, Newton work). Imports no definition module and no cupy (the
electrostatics / currents, AC and transient definitions import it)."""
from ...core.model_check import ERROR
from ...fem.diffusion import painted_fraction
from ...model.definition_helpers import evaluates_to, merged_materials, plain_number, spec_merged_materials
from ...model.schema import Issue, Param, model_check_level, refusal_issue
from ...model.varied_values import stays_idle
from .fields_ac import DISPERSION_PROPERTY_NAMES
from .fields_transient import (FERRO_MODELS, FERRO_PARAMETERS, MAX_FERRO_FEEDBACK, ferro_feedback_refusal,
                               ferro_parameter_problems)

FERRO_TYPE_NAME = 'electric_currents_transient'   # = definition_transient.CURRENTS_TRANSIENT_TYPE_NAME (not imported)
# per material point and sub-increment of the model (ferroelectric._integrate_host): float64 passes (Langevin, slopes,
# updates) and flops of the numba form, per component; the vector model (ferroelectric_vector._integrate_host) per
# entry of its d x d tensors (outer products, X, the adjugate, the product, the symmetric part) on top
SUBSTEP_PASSES = 30
SUBSTEP_FLOPS = 60
VECTOR_SUBSTEP_PASSES = 25
FERRO_MODEL_SETTING = 'ferroelectric_model'
_REQUIRED = FERRO_PARAMETERS[:3]   # ferro_ps, ferro_a, ferro_k (ferro_c and ferro_alpha default to 0)

_HELP = ('Ferroelectric hysteresis (electric_currents_transient only): an electric Jiles-Atherton model P(E, history) '
         'per axis (component-wise: exact for fields along one axis, an approximation for rotating fields) or, with '
         "the physics setting ferroelectric_model 'vector', the isotropic vector model, with D = "
         'eps0 eps_dc E + P, eps_dc then the background (lattice) permittivity. An element is hysteretic where ferro_ps '
         '> 0; it needs ferro_a, ferro_k > 0 in the same material, ferro_c and ferro_alpha default to 0, and ferro_alpha '
         'ferro_ps (2 (1 - ferro_c) / ferro_k + ferro_c / (3 ferro_a)) < ' + f'{MAX_FERRO_FEEDBACK:g}' + " (up "
         "to 1 with model_check 'warning'). Each "
         'time step is then nonlinear (Newton; a tangent is re-solved by CG on the factor of an earlier one when that '
         'converges, else factorised). Not with dielectric dispersion '
         '(relaxation_*, debye_poles, lorentz_poles, drude_tau) in the same material, not inside infinite elements; '
         'other electric types refuse it. Constant during a run. ')


def _param(name, label, unit, maximum, help_text, tip):
    return Param(name, 'float', None, label=label, unit=unit, min=0.0, max=maximum, help=_HELP + help_text, tip=tip,
                 optional=True, expands_to=(name,))


FERRO_MATERIAL_PROPERTIES = (
    _param('ferro_ps', 'Ferroelectric saturation polarisation', 'C/m^2', None,
           'Ps: the polarisation the anhysteretic curve Ps L((E + alpha P) / a) approaches. Typical: PZT 0.3 - 0.5, '
           'BaTiO3 0.26, PVDF 0.05 - 0.1.',
           'Largest electric polarisation of the ferroelectric; empty means no hysteresis.'),
    _param('ferro_a', 'Ferroelectric anhysteretic shape', 'V/m', None,
           'a: field width of the anhysteretic curve (with alpha: alpha ferro_ps / 3 < ferro_a).',
           'Field scale over which the polarisation saturates.'),
    _param('ferro_k', 'Ferroelectric pinning', 'V/m', None,
           'k: domain-wall pinning, about the coercive field E_c (PZT ~ 1e6, BaTiO3 ~ 1e5, PVDF ~ 5e7).',
           'Pinning strength; roughly the field that reverses the polarisation.'),
    _param('ferro_c', 'Ferroelectric reversibility', '1', 1.0,
           'c in [0, 1): reversible share of the polarisation change.',
           'Share of reversible polarisation, 0 to below 1.'),
    _param('ferro_alpha', 'Ferroelectric coupling', 'm/F', None,
           'alpha >= 0: inter-domain coupling of the effective field E + alpha P (alpha P in V/m).',
           'Coupling between domains; 0 leaves it out.'),
)


FERRO_MODEL_PARAM = Param(
    FERRO_MODEL_SETTING, 'choice', FERRO_MODELS[0], label='Ferroelectric model', choices=FERRO_MODELS,
    choice_labels=(('component', 'Separately along each axis'), ('vector', 'Vector (rotating fields)')),
    help="Ferroelectric materials only (ferro_ps > 0). 'component': a scalar electric Jiles-Atherton model along each "
         "axis (x, y [, z]; axisymmetric r and z) independently, exact for fields along one axis, a diagonal "
         "differential permittivity; 'vector': the isotropic vector model (anhysteretic polarisation Ps L(|Ee| / a) "
         'along Ee, the pinning term along the gap Pan - Pirr: ferroelectric_vector.py), a full symmetric dP / dE '
         '(about 4 times the model work per material point), rotationally invariant: the rotational hysteresis of '
         'rotating fields. Both agree for fields along one axis; the same ferro_* parameter rules.',
    tip='How the ferroelectric hysteresis treats fields that change direction. Choose the vector model for rotating '
        'fields; only used by ferroelectric materials.')


def ferro_substep_values(dimensions, model) -> float:
    """float64 passes per material point and sub-increment of the ferroelectric model of `model` (FERRO_MODELS) in
    `dimensions` components (time estimate)."""
    if model not in FERRO_MODELS:
        raise ValueError(f"ferroelectric_model must be one of {', '.join(FERRO_MODELS)}, got {model!r}")
    values = SUBSTEP_PASSES * dimensions
    return values + (VECTOR_SUBSTEP_PASSES * dimensions * dimensions if model == 'vector' else 0)


def _ferro_set(properties) -> bool:
    return any(properties.get(name) is not None for name in FERRO_PARAMETERS)


def ferroelectric_issues(vctx) -> list:
    """Errors at each selected material (library merged) setting a ferro_* property: ferro_ps unset or 0 beside the
    others (a warning: no hysteresis), ferro_a or ferro_k missing, plain values breaking ferro_parameter_problems,
    dielectric dispersion properties in the same material (one polarisation model per material)."""
    issues = []
    for material, properties, _ in merged_materials(vctx):
        if properties is None or not material.selection or not _ferro_set(properties):
            continue
        path = ('material', material.name)
        if not evaluates_to(properties.get('ferro_ps'), vctx.parameters, lambda value: value != 0.0):
            if stays_idle(vctx, properties, ('ferro_ps',)):
                issues.append(Issue('warning', path, 'ferro_* parameters without ferro_ps > 0 have no effect (no '
                                                     'ferroelectric hysteresis)'))
            continue
        missing = [name for name in _REQUIRED if properties.get(name) is None]
        if missing:
            issues.append(Issue('error', path, f"ferro_ps needs {' and '.join(missing)} > 0 in the same material "
                                               '(the ferroelectric hysteresis model)'))
            continue
        if any(properties.get(name) is not None for name in DISPERSION_PROPERTY_NAMES):
            issues.append(Issue('error', path, 'ferroelectric hysteresis (ferro_ps) and dielectric dispersion '
                                               '(relaxation_* / debye_poles / lorentz_poles / drude_tau / eps_dc_loss) '
                                               'in one material: choose one polarisation model'))
        numbers = [plain_number(properties.get(name), vctx.parameters) if properties.get(name) is not None else 0.0
                   for name in FERRO_PARAMETERS]
        if all(value is not None for value in numbers):
            problems = ferro_parameter_problems(*numbers)
            issues.extend(Issue('error', path, f'ferroelectric hysteresis needs {problem}') for problem in problems)
            refusal = None if problems else ferro_feedback_refusal(*numbers)
            if refusal is not None and model_check_level(vctx.spec) == ERROR:   # overridden: the solver's model reports
                issues.append(refusal_issue(vctx.spec, path, *refusal))
        else:
            issues.append(Issue('warning', path, 'a ferro_* parameter depends on a field or the time: the run stops '
                                                 'if it changes after the start (the committed polarisation does not '
                                                 'carry over); its values are checked at the start only'))
    return issues


def ferroelectric_refusal(vctx, physics_spec, type_name) -> list:
    """Error at the physics when a selected material (library merged) may set ferro_ps != 0: only
    electric_currents_transient models ferroelectric hysteresis (reported by the first physics of the type)."""
    first = next((physics for physics in vctx.spec.physics if physics.type == type_name), None)
    if first is not None and first.name != physics_spec.name:
        return []
    names = [material.name for material, properties, _ in merged_materials(vctx)
             if properties is not None and material.selection
             and evaluates_to(properties.get('ferro_ps'), vctx.parameters, lambda value: value != 0.0)]
    if not names:
        return []
    return [Issue('error', ('physics', physics_spec.name),
                  f"material(s) {', '.join(names)} are ferroelectric (ferro_ps > 0), which {type_name} does not "
                  f'model (it would treat them as linear dielectrics with eps_dc): use {FERRO_TYPE_NAME}, or remove '
                  'ferro_ps from the material')]


def ferroelectric_element_count(spec, mesh) -> float:
    """Estimated hysteretic elements: the painted share (fem.diffusion.painted_fraction) of the selected materials
    (library merged) setting ferro_ps (any value but a plain 0) x the mesh elements; 0 without."""
    names = [material.name for material, properties, _ in spec_merged_materials(spec)
             if properties is not None and material.selection and properties.get('ferro_ps') not in (None, 0, 0.0)]
    if not names:
        return 0.0
    return painted_fraction(mesh, names) * float(mesh.n_elements)
