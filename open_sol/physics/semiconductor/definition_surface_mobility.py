"""Model-layer feature of the surface (inversion-layer) mobility of drift_diffusion: surface_mobility (Lombardi et al.
1988 normal-field degradation, lagged normal field); imported by definition.py."""
from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import FeatureType, Param

SURFACE_MOBILITY_FEATURE_TYPE = 'surface_mobility'
# silicon (Lombardi et al. 1988, Sentaurus defaults) in SI: B [m/s], C [m^(5/3) V^(-2/3) s^-1] at 300 K with N in
# units of N0 = 1e6 1/m^3 (1 cm^-3), lambda, delta [V/s]; electrons B 4.75e7 cm/s, C 580 cm^(5/3) V^(-2/3) s^-1, delta
# 5.82e14 cm^2/(V s) at E in V/cm; holes 9.925e6, 2947, 2.0546e14 (C_SI = C_cgs x 1e-2^(5/3); delta_SI = delta_cgs)
LOMBARDI_SILICON = {'electron': (4.75e5, 0.26921, 0.125, 5.82e14), 'hole': (9.925e4, 1.3679, 0.0317, 2.0546e14)}
_SYMBOLS = (('b', 'B', 'm/s', 'acoustic-phonon field coefficient B of mu_ac = B / E + ...'),
            ('c', 'C', 'm^(5/3)/(V^(2/3) s)', 'acoustic-phonon coefficient C of ... + C (N / N0)^lambda / ((T / 300 K) '
                                              'E^(1/3)), N0 = 1e6 1/m^3'),
            ('lambda', 'lambda', '1', 'doping exponent lambda of (N / N0)^lambda'),
            ('delta', 'delta', 'V/s', 'surface-roughness coefficient delta of mu_sr = delta / E^2'))


def _params():
    params = []
    for carrier, suffix in (('electron', 'n'), ('hole', 'p')):
        for index, (name, symbol, unit, meaning) in enumerate(_SYMBOLS):
            default = LOMBARDI_SILICON[carrier][index]
            positive = name in ('b', 'delta')
            params.append(Param(f'{name}_{suffix}', 'float', default, label=f'{carrier.capitalize()} {symbol}',
                                unit=unit, min=0.0, min_exclusive=positive,
                                help=f'{carrier.capitalize()} {meaning}; silicon {default:g} (Lombardi et al. 1988).',
                                tip=f'Lombardi coefficient {symbol} of the {carrier}s; the default is silicon.'))
    return tuple(params)


def _apply_surface_mobility(ctx, solver, feature_spec, values, selection):
    electron = tuple(values[f'{name}_n'] for name, _, _, _ in _SYMBOLS)
    hole = tuple(values[f'{name}_p'] for name, _, _, _ in _SYMBOLS)
    solver.set_surface_mobility(ctx.domain_mask(selection.entities), electron, hole)


SURFACE_MOBILITY_FEATURE = FeatureType(
    SURFACE_MOBILITY_FEATURE_TYPE, 'Surface mobility (Lombardi)', 'domain_condition', 'domain',
    params=_params(),
    summary='Lowers the mobility in strong fields normal to the current, as in the inversion layer of a MOSFET '
            '(acoustic-phonon and surface-roughness scattering, Lombardi model).',
    description='1 / mu = 1 / mu_bulk + 1 / mu_ac + 1 / mu_sr per face (triangles: edge) of the selection (tensor: both '
                'cells selected and semiconductor; triangles: the edges of selected semiconductor elements), mu_ac = B '
                '/ E + C (N / N0)^lambda / ((T / 300 K) E^(1/3)), mu_sr = delta / E^2, N = N_D + N_A of the face, '
                'mu_bulk the material or doping_dependent_mobility value; field_dependent_mobility then saturates '
                'the reduced low-field mobility. E is the field normal to the face direction (the current direction '
                'of an SG face): tensor meshes, the mean over the two cells of their gradient components along the '
                'other axes, each cell gradient over its faces to semiconductor neighbours only (one-sided at an '
                'oxide: the field inside the semiconductor); triangles, the mean over the semiconductor elements of '
                'the edge of |E_K x t| (tetrahedra: |E_K - (E_K . t) t|). The normal field is lagged: each solve '
                're-solves with the normal field of the '
                'previous converged state until the factors change by less than 1e-7 (an error after 40 re-solves), '
                'so the stationary state is self-consistent, but the Newton Jacobian and the small-signal AC '
                'analysis hold the factors fixed (no d mu / d E_perp term: the AC response omits the mobility '
                'modulation by the gate field). A first build starts from E = 0.',
    apply=_apply_surface_mobility, grids=(TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH))
