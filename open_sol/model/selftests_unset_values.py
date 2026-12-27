"""Self-test of the messages about unset material values (model.unset_values): validate names exactly the materials
that leave a value unset which counts, and stays silent for an explicit 0 and for neutral properties. CPU only
(specs() is empty)."""
from .schema import EIGENFREQUENCY_STUDY, SelfTestCase
from .spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec, StudySpec)

_SIZE = 4e-6      # m
_CELL = 100e-9    # m, validation only
_AIR = {'eps_r': 1.0, 'k': 0.03}


def _spec(core, physics, study=EIGENFREQUENCY_STUDY):
    """2D window of air with one square of the core properties and one physics."""
    spec = ModelSpec(title='Self-test: unset material values', domain=DomainSpec(size_x=_SIZE, size_y=_SIZE))
    spec.mesh = MeshSpec(mode='uniform', dx=_CELL)
    spec.geometry = [GeometrySpec('square', 'rectangle', {'x0': 1e-6, 'y0': 1e-6, 'x1': 3e-6, 'y1': 3e-6})]
    spec.materials = [MaterialSpec('air', properties=dict(_AIR), selection=['all']),
                      MaterialSpec('core', properties=core, selection=['square'])]
    spec.physics = [physics]
    spec.study = StudySpec(study)
    return spec


def _em(*features):
    return PhysicsSpec('em', 'em_fdfd_ez', features=list(features))


def _cases():
    """(case name, spec, expected {start of the message after 'no ': level})."""
    heat = PhysicsSpec('heat', 'heat', features=[FeatureSpec('held', 'temperature', ['x_lo'], {'T': 300.0})])
    metal = FeatureSpec('metal', 'pec_domain', ['square'])
    permittivity, absorption = "permittivity set for 'core':", "absorption set for 'core':"
    return (
        ('unset_eps_r', _spec({'k': 1.0}, _em()), {permittivity: 'warning'}),
        ('unset_eps_r_under_a_conductor', _spec({'k': 1.0}, _em(metal)), {}),
        ('unset_loss', _spec({'eps_r': 4.0}, _em()), {absorption: 'warning'}),   # mu_r and eps_zz stay silent
        ('unset_loss_driven', _spec({'eps_r': 4.0}, _em(), 'stationary'), {absorption: 'info'}),
        ('loss_set_to_0', _spec({'eps_r': 4.0, 'sigma_e': 0.0}, _em()), {}),
        ('unset_k', _spec({'eps_r': 4.0}, heat, 'stationary'), {"thermal conductivity set for 'core':": 'warning'}),
        ('k_set_to_0', _spec({'eps_r': 4.0, 'k': 0.0}, heat, 'stationary'), {}),
        ('unset_rho_steady', _spec({'k': 1.0}, heat, 'stationary'), {}))


def _check_unset_values(results_by_name):
    """Per case the messages 'no <value> set for <materials>:' equal the expected ones; error = failed cases."""
    from .schema import get_registry
    from .validate import validate

    registry = get_registry()
    details, failed = {}, []
    for name, spec, expected in _cases():
        found = {issue.message[3:issue.message.index(':') + 1]: issue.level for issue in validate(spec, registry)
                 if issue.message.startswith('no ') and ' set for ' in issue.message}
        details[name] = found
        if found != expected:
            failed.append(name)
    return {'measured': len(failed), 'expected': 0, 'error': float(len(failed)), 'tolerance': 0.0,
            'details': {'failed': failed, 'cases': details}}


UNSET_VALUES_SELFTEST_CASES = (
    SelfTestCase(
        name='model_unset_material_values',
        label='Messages about unset material values',
        description='CPU validation runs (model.unset_values): an unset eps_r and an unset absorption of em_fdfd_ez '
                    '(warning for resonances, note for a driven solve) and an unset k of heat are named with their '
                    'material; an explicit 0, a material under a pec_domain, rho in a steady solve and the neutral '
                    'mu_r and eps_zz stay silent. error = number of failed cases, tolerance 0.',
        specs=lambda: {},
        check=_check_unset_values,
        max_wall_time=30.0),
)
