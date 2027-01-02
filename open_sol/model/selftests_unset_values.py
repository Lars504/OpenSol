"""Self-tests of what validate says about a model that would be computed otherwise than it reads, CPU only (specs() is
empty): unset material values (model.unset_values: exactly the materials that leave a value unset which counts, silent
for an explicit 0 and for neutral properties), and conditions that another one on the same face or object would replace
(definition_helpers.face_conflicts, definition_common.support_conflicts)."""
from .schema import EIGENFREQUENCY_STUDY, SelfTestCase
from .spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec, StudySpec)

_SIZE = 4e-6      # m
_CELL = 100e-9    # m, validation only
_AIR = {'eps_r': 1.0, 'k': 0.03}
_ELSEWHERE = 'the library absorption'   # start of the message about a value measured at another wavelength


def _spec(core, physics, study=EIGENFREQUENCY_STUDY, library=None):
    """2D window of air with one square of the core material and one physics (or a list)."""
    spec = ModelSpec(title='Self-test: unset material values', domain=DomainSpec(size_x=_SIZE, size_y=_SIZE))
    spec.mesh = MeshSpec(mode='uniform', dx=_CELL)
    spec.geometry = [GeometrySpec('square', 'rectangle', {'x0': 1e-6, 'y0': 1e-6, 'x1': 3e-6, 'y1': 3e-6})]
    spec.materials = [MaterialSpec('air', properties=dict(_AIR), selection=['all']),
                      MaterialSpec('core', library=library, properties=core, selection=['square'])]
    spec.physics = physics if isinstance(physics, list) else [physics]
    spec.study = StudySpec(study)
    return spec


def _em(*features):
    return PhysicsSpec('em', 'em_fdfd_ez', features=list(features))


def _prestress_spec(solved):
    """A solid beside a film whose modes are sought; solved: StudySpec.solved_physics."""
    film = {'youngs_modulus': 250e9, 'poisson_ratio': 0.23, 'rho': 3100.0, 'tension': 50.0, 'areal_density': 1.5e-4,
            'loss_factor': 0.0}
    spec = _spec(film, [PhysicsSpec('solid', 'solid_mechanics'), PhysicsSpec('film', 'membrane')])
    spec.mesh.kind, spec.study.solved_physics = 'triangles', solved
    return spec


def _cases():
    """(case name, spec, expected {start of the message after 'no ': level})."""
    heat = PhysicsSpec('heat', 'heat', features=[FeatureSpec('held', 'temperature', ['x_lo'], {'T': 300.0})])
    metal = FeatureSpec('metal', 'pec_domain', ['square'])
    pair = [_em(), PhysicsSpec('em_hz', 'em_fdfd_hz')]
    green = PhysicsSpec('em', 'em_fdfd_ez', settings={'wavelength': 780e-9})
    permittivity, absorption = "permittivity set for 'core':", "absorption set for 'core':"
    return (
        ('loss_of_a_solved_solid', _prestress_spec([]), {"mechanical loss set for 'core':": 'warning'}),
        ('loss_of_a_background_solid', _prestress_spec(['film']), {}),
        ('unset_eps_r', _spec({'k': 1.0}, _em()), {permittivity: 'warning'}),
        ('unset_eps_r_under_a_conductor', _spec({'k': 1.0}, _em(metal)), {}),
        ('unset_loss', _spec({'eps_r': 4.0}, _em()), {absorption: 'warning'}),   # mu_r and eps_zz stay silent
        ('unset_loss_driven', _spec({'eps_r': 4.0}, _em(), 'stationary'), {absorption: 'warning'}),
        ('unset_loss_of_two_physics', _spec({'eps_r': 4.0}, pair, 'stationary'), {absorption: 'warning'}),
        ('library_loss', _spec({}, _em(), 'stationary', 'silica'), {}),
        ('library_loss_elsewhere', _spec({}, green, 'stationary', 'silica'), {_ELSEWHERE: 'warning'}),
        ('library_loss_elsewhere_set_to_0', _spec({'sigma_e': 0.0}, green, 'stationary', 'silica'), {}),
        ('loss_set_to_0', _spec({'eps_r': 4.0, 'sigma_e': 0.0}, _em()), {}),
        ('unset_k', _spec({'eps_r': 4.0}, heat, 'stationary'), {"thermal conductivity set for 'core':": 'warning'}),
        ('k_set_to_0', _spec({'eps_r': 4.0, 'k': 0.0}, heat, 'stationary'), {}),
        ('unset_rho_steady', _spec({'k': 1.0}, heat, 'stationary'), {}))


def _check_unset_values(results_by_name):
    """Per case the messages 'no <value> set for <materials>:' and those about a library absorption measured at another
    wavelength equal the expected ones, each once; error = failed cases."""
    from .schema import get_registry
    from .validate import validate

    registry = get_registry()
    details, failed = {}, []
    for name, spec, expected in _cases():
        found = {}
        for issue in validate(spec, registry):
            if issue.message.startswith('no ') and ' set for ' in issue.message:
                key = issue.message[3:issue.message.index(':') + 1]
            elif issue.message.startswith(_ELSEWHERE):
                key = _ELSEWHERE
            else:
                continue
            found[key + ' again' if key in found else key] = issue.level
        details[name] = found
        if found != expected:
            failed.append(name)
    return {'measured': len(failed), 'expected': 0, 'error': float(len(failed)), 'tolerance': 0.0,
            'details': {'failed': failed, 'cases': details}}


_DROPPED, _NAMES = 'would be dropped there', ('first', 'second', 'third')


def _pair_cases():
    """(case name, physics type, its settings, [(feature type, place, params)], what the one error says is dropped; None:
    no error)."""
    absorber, moving = ('impedance', 'x_hi', {'impedance': 400.0}), ('vibrating_boundary', 'x_hi', {'velocity': 1e-3})
    clamp, glide = ('fixed', 'x_hi', {}), ('roller', 'x_hi', {})
    walls = [('dirichlet', 'x_hi', {'equation': equation, 'value': value}) for equation, value in (
        (1, '0'), (2, '1'), (1, '2'))]
    sound, solid, pde = 'pressure_acoustics', 'solid_mechanics', 'coefficient_form_pde'
    return (
        ('absorber_under_a_moving_wall', sound, {}, [absorber, moving], "'first' (impedance)"),
        ('three_on_a_face', sound, {}, [absorber, moving, ('sound_hard', 'x_hi', {})],
         "'first' (impedance), 'second' (vibrating_boundary)"),
        ('both_on_an_outline_add_up', sound, {}, [(kind, 'square', params) for kind, _, params in (absorber, moving)],
         None),
        ('held_outline', sound, {}, [('impedance', 'square', {}), ('sound_soft', 'square', {})], "'first' (impedance)"),
        ('a_wall_layer_adds', sound, {}, [('thermoviscous_boundary_layer', 'x_hi', {}), moving], None),
        ('supports_at_one_value', solid, {}, [clamp, glide, ('displacement', 'x_hi', {'u_y': 0.0})], None),
        ('supports_at_two_values', solid, {}, [glide, ('displacement', 'x_hi', {'u_x': 1e-9})], "so 'first'"),
        ('supports_of_two_components', solid, {}, [glide, ('displacement', 'x_hi', {'u_y': 1e-9})], None),
        ('two_equations', pde, {'n_variables': 2}, walls[:2], None),
        ('one_equation', pde, {'n_variables': 2}, walls, "'first' (dirichlet)"))


def _check_dropped_conditions(_results_by_name):
    """Per case the error of validate that names what would be dropped (none expected: none), and a warning in its place
    with model_check 'warning'; error = failed cases."""
    from .schema import STATIONARY_STUDY, get_registry
    from .validate import validate
    registry = get_registry()
    details, failed = {}, []
    for name, kind, settings, features, dropped in _pair_cases():
        spec = _spec({}, PhysicsSpec('part', kind, settings=settings, features=[
            FeatureSpec(label, feature, [place], params) for label, (feature, place, params) in zip(_NAMES, features)]),
                     STATIONARY_STUDY)
        spec.mesh.kind = 'triangles'
        for model_check in ('error', 'warning'):
            spec.solver_defaults.model_check = model_check
            found = [(issue.level, issue.message) for issue in validate(spec, registry) if _DROPPED in issue.message]
            details[f'{name}, model_check {model_check}'] = found
            good = not found if dropped is None else (
                len(found) == 1 and found[0][0] == model_check and f'{dropped} {_DROPPED}' in found[0][1])
            if not good:
                failed.append(f'{name}, model_check {model_check}')
    return {'measured': len(failed), 'expected': 0, 'error': float(len(failed)), 'tolerance': 0.0,
            'details': {'failed': failed, 'cases': details}}


UNSET_VALUES_SELFTEST_CASES = (
    SelfTestCase(
        name='model_dropped_conditions',
        label='Conditions that another one would replace',
        description='CPU validation runs of two or three boundary features on one face or object: an impedance under a '
                    'vibrating_boundary on an outer face, an impedance on a held outline, two supports that hold one '
                    'displacement component at different values and two dirichlet features of one equation are errors '
                    'that name what would be dropped (a warning with solver_defaults.model_check); conditions that add '
                    'up (on an outline, a thermoviscous_boundary_layer), supports at one value or of two components and '
                    'two equations stay silent. error = number of failed cases, tolerance 0.',
        specs=lambda: {},
        check=_check_dropped_conditions,
        max_wall_time=30.0),
    SelfTestCase(
        name='model_unset_material_values',
        label='Messages about unset material values',
        description='CPU validation runs (model.unset_values): an unset eps_r and an unset absorption of em_fdfd_ez '
                    '(resonances and a driven solve; once for two physics), the library absorption of silica at 780 nm '
                    'and an unset k of heat are named with their material, the mechanical loss of a solid only where the '
                    'study solves its vibration (not for a static background); an explicit 0, a material under a '
                    'pec_domain, rho in a steady solve and the neutral '
                    'mu_r and eps_zz stay silent. error = number of failed cases, tolerance 0.',
        specs=lambda: {},
        check=_check_unset_values,
        max_wall_time=30.0),
)
