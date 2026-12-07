"""Model-layer features of the field-driven generation terms of drift_diffusion (tensor meshes): impact_ionization
(edge-based avalanche generation); imported by definition.py."""
from ...core.constants import TENSOR_MESH
from ...model.schema import FeatureType, Param
from .carrier_models import (CHYNOWETH, IMPACT_MODELS, OKUTO_CROWELL, VAN_OVERSTRAETEN, VAN_OVERSTRAETEN_SILICON)

_COEFFICIENT_MODELS = (CHYNOWETH, VAN_OVERSTRAETEN)
_COEFFICIENTS = (('a_n', 'electron', 'a', '1/m'), ('b_n', 'electron', 'b', 'V/m'), ('a_p', 'hole', 'a', '1/m'),
                 ('b_p', 'hole', 'b', 'V/m'))


def _coefficient_params():
    params = []
    for name, carrier, symbol, unit in _COEFFICIENTS:
        default = VAN_OVERSTRAETEN_SILICON[carrier][0 if symbol == 'a' else 1]
        params.append(Param(name, 'float', None, label=f'{carrier.capitalize()} {symbol}', unit=unit, min=0.0,
                            min_exclusive=True, optional=True, visible_if=(('model', _COEFFICIENT_MODELS),),
                            help=f'{symbol} of alpha = a exp(-b / E) for {carrier}s; empty = silicon (van Overstraeten '
                                 f'and de Man 1970: {default:g} {unit}; holes: the low-field branch). '
                                 'van_overstraeten_de_man scales a and b by gamma(T).',
                            tip=f'Chynoweth coefficient {symbol} of the {carrier}s; empty uses the silicon value.'))
    return tuple(params)


def _apply_impact(ctx, solver, feature_spec, values, selection):
    coefficients = None
    if values['model'] in _COEFFICIENT_MODELS:
        given = tuple(values[name] for name, _, _, _ in _COEFFICIENTS)
        coefficients = None if all(value is None for value in given) else given
    solver.set_impact_ionization(ctx.domain_mask(selection.entities), values['model'], coefficients)


IMPACT_FEATURE = FeatureType(
    'impact_ionization', 'Impact ionization', 'domain_condition', 'domain',
    params=(Param('model', 'choice', VAN_OVERSTRAETEN, label='Model', choices=IMPACT_MODELS,
                  choice_labels=((VAN_OVERSTRAETEN, 'van Overstraeten-de Man (silicon, temperature-scaled)'),
                                 (CHYNOWETH, 'Chynoweth (own a, b)'),
                                 (OKUTO_CROWELL, 'Okuto-Crowell (silicon)')),
                  help="Ionisation coefficients alpha(E) [1/m]. 'chynoweth': a exp(-b / E). "
                       "'van_overstraeten_de_man': the same with a, b x gamma(T) = tanh(E_op / 2 k 300 K) / tanh(E_op / "
                       "2 k T), E_op 63 meV (silicon defaults a_n 7.03e7 1/m, b_n 1.231e8 V/m, a_p 1.582e8, b_p "
                       "2.036e8). 'okuto_crowell': a (1 + c (T - 300)) E exp(-(b (1 + d (T - 300)) / E)^2), silicon "
                       '(Okuto and Crowell 1975).',
                  tip='Formula for how many electron-hole pairs a carrier creates per metre in a strong field.'),
            *_coefficient_params()),
    summary='Avalanche generation by carriers accelerated in strong fields (breakdown, avalanche photodiodes, '
            'multiplication).',
    description='G_ii = (alpha_n(E) |J_n| + alpha_p(E) |J_p|) / q, edge-based: on every face between two free '
                'semiconductor cells of the selection (contact cells excluded, so the contact currents stay exact face '
                'sums), alpha of the field along the face E = |psi_hi - psi_lo| / the centre distance and J the SG '
                'face current, over the edge volume (centre distance x face area), half to each cell; in Newton with '
                'the exact Jacobian (it couples both carriers of both cells). The x and y faces each tile the window '
                'once, so the rate is exact for currents along a grid axis and up to sqrt 2 high for diagonal ones. '
                'Outer cells and cells next to contacts get half their edge volume. The recombination field shows the '
                'net rate (minus G_ii). Breakdown itself (M -> infinity) has no steady state: Newton then fails; ramp '
                'the bias (max_bias_step) and stop below it. Tensor meshes only.',
    apply=_apply_impact, grids=(TENSOR_MESH,))
