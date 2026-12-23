"""Self-test of heat_superfluid_temperature (definitions_superfluid.py registers it): films above a bath on solids that are
warmer at one end, planar, on the wall of a cylinder (r, z) and on top of a slab in 3D."""
# The solid conducts between two held sides, so its temperature is linear and the film at height H above the bath has
#   h = (alpha / (g H - int_T0^T s dT'))^(1/3):
# at equal chemical potential the warm film is thicker (helium flows towards heat), about 4 % here. Without surface tension
# the thickness follows the temperature point by point; its extremes lie on the held sides.
import numpy as np

from ..core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ..model.schema import STATIONARY_STUDY, SelfTestCase
from ..model.selftest_helpers import SubChecks, cpu_defaults, with_exact_cg
from ..model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                          PhysicsSpec, StudySpec)

_HEAT, _FILM = 'heat', 'film'
_COLD, _WARM = 0.5, 0.6                      # K
_ALPHA, _GRAVITY, _HEIGHT = 2.6e-24, 9.80665, 0.1
_SIDE = 2e-6                                 # m
_TOLERANCE = 1e-5                            # float32 conductivity, a linear temperature is exact


def _spec(film_type, size, held, geometry=(), heat_settings=None, **coating):
    """held: the cold and the warm side; coating: params of the film feature."""
    solid = [geometry[0].name] if geometry else ['all']
    three_d = 'size_z' in size
    return with_exact_cg(ModelSpec(
        title=f'Self-test: film on a warm solid ({film_type})', domain=DomainSpec(**size), geometry=list(geometry),
        materials=[MaterialSpec('substrate', properties={'k': 1.0, 'alpha_vdw': _ALPHA}, selection=solid)],
        physics=[PhysicsSpec(_HEAT, 'heat', settings={'T0': _COLD, **(heat_settings or {})}, features=[
                     FeatureSpec(f'held_{side}', 'temperature', [side], {'temperature': temperature})
                     for side, temperature in zip(held, (_COLD, _WARM))]),
                 PhysicsSpec(_FILM, film_type, settings={
                     'temperature': _COLD, 'filling': 'reservoir_height', 'reservoir_height': _HEIGHT,
                     'gravity': _GRAVITY, 'surface_tension': False}, features=[
                         FeatureSpec('coating', 'film', solid, {'alpha_vdw': _ALPHA, **coating}),
                         FeatureSpec('rest', 'film_table')])],
        couplings=[CouplingSpec('warming', 'heat_superfluid_temperature', _HEAT, _FILM)],
        meshes=[MeshSpec(name='mesh', kind=TETRAHEDRON_MESH if three_d else TRIANGLE_MESH, mode='uniform',
                         dx=_SIDE / (4 if three_d else 10), mesher='builtin')],
        solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY)), (_HEAT,))


def _specs():
    plane = {'size_x': _SIDE, 'size_y': _SIDE}
    return {
        'plane': _spec('superfluid_film', plane, ('x_lo', 'x_hi')),
        'plane_linear': _spec('superfluid_film', plane, ('x_lo', 'x_hi'), heat_settings={'discretization': 'linear'}),
        'cylinder': _spec('superfluid_film_axisymmetric', plane, ('y_lo', 'y_hi'),
                          [GeometrySpec('post', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': 0.5 * _SIDE, 'y1': _SIDE})],
                          {'geometry': 'axisymmetric'}, coat_top=False, coat_underside=False),
        'slab': _spec('superfluid_film_3d', {**plane, 'size_z': _SIDE}, ('x_lo', 'x_hi'),
                      [GeometrySpec('slab', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': 0.0, 'x1': _SIDE, 'y1': _SIDE,
                                                    'z1': 0.5 * _SIDE})])}


# height [m] of the cold and of the warm end above the origin of the drawing
_ENDS = {'plane': (0.0, 0.0), 'plane_linear': (0.0, 0.0), 'cylinder': (0.0, _SIDE), 'slab': (0.5 * _SIDE, 0.5 * _SIDE)}


def _check(results_by_name):
    from ..physics.superfluid.helium_data import entropy_integral
    checks = SubChecks()
    lift = entropy_integral(_WARM) - entropy_integral(_COLD)
    checks.add_relative('phonon_entropy', lift, 1.73 * (_WARM ** 4 - _COLD ** 4), 0.05)
    for name, (cold, warm) in _ENDS.items():
        table = results_by_name[name].result(_FILM, 'rest')
        thin, thick = (float(table['rows'][0][table['columns'].index(f'thickness_{end}')]) for end in ('min', 'max'))
        checks.add_relative(f'{name}_cold', thin, float(np.cbrt(_ALPHA / (_GRAVITY * (_HEIGHT + cold)))), _TOLERANCE)
        checks.add_relative(f'{name}_warm', thick, float(np.cbrt(_ALPHA / (_GRAVITY * (_HEIGHT + warm) - lift))),
                            _TOLERANCE)
        checks.add_bound(f'{name}_thicker_where_warm', thick / thin, 1.03, at_least=True)
    return checks.result()


SUPERFLUID_COUPLING_CASES = (
    SelfTestCase(
        'heat_superfluid_temperature', 'Heat -> superfluid film: thicker where the solid is warm',
        'Solids between a side at 0.5 K and one at 0.6 K, coated with a film fed from a bath 0.1 m below: smallest and '
        "largest thickness against h = (alpha / (g H - int s dT))^(1/3) on a plane (quadratic and linear heat elements), on "
        f'the wall of a cylinder (r, z) and on top of a slab of tetrahedra, to {_TOLERANCE:g}.',
        specs=_specs, check=_check),
)
