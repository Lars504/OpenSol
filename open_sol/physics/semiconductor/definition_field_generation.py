"""Model-layer features of the field-driven generation terms of drift_diffusion (tensor meshes): impact_ionization
(edge-based avalanche generation) and band_to_band_tunneling (Hurkx); imported by definition.py."""
from ...core.constants import TENSOR_MESH
from ...model.schema import FeatureType, Param
from .carrier_models import (CHYNOWETH, HURKX_SILICON, IMPACT_MODELS, OKUTO_CROWELL, VAN_OVERSTRAETEN,
                             VAN_OVERSTRAETEN_SILICON)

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


def _apply_tunneling(ctx, solver, feature_spec, values, selection):
    solver.set_band_to_band_tunneling(ctx.domain_mask(selection.entities), values['prefactor'],
                                      values['characteristic_field'], values['field_exponent'])


TUNNELING_FEATURE = FeatureType(
    'band_to_band_tunneling', 'Band-to-band tunnelling', 'domain_condition', 'domain',
    params=(Param('prefactor', 'float', HURKX_SILICON[0], label='Prefactor A', unit='1/(m^3 s)', min=0.0,
                  help='A of R = A D (E / 1 V/m)^P exp(-B / E); silicon (Hurkx et al. 1992) 4e14 cm^-3 s^-1 at (E / '
                       '1 V/cm)^2.5 = 4e15 in SI with E in V/m.',
                  tip='Strength of the tunnelling generation.'),
            Param('characteristic_field', 'float', HURKX_SILICON[1], label='Characteristic field B', unit='V/m',
                  min=0.0, min_exclusive=True,
                  help='B of exp(-B / E); silicon 1.9e9 V/m (1.9e7 V/cm). Tunnelling matters once E reaches ~B / 30 '
                       '(~6e7 V/m in silicon: junctions doped above ~1e24 1/m^3).',
                  tip='Field scale of the tunnelling; the rate switches on steeply near a few percent of it.'),
            Param('field_exponent', 'float', HURKX_SILICON[2], label='Field exponent P', unit='1', min=0.0,
                  help='P of (E / 1 V/m)^P: 2.5 for indirect (phonon-assisted) silicon, 2 for direct gaps.',
                  tip='Power of the field in the tunnelling rate; 2.5 for silicon.')),
    summary='Band-to-band (Zener) tunnelling generation in strong junction fields (Hurkx model), e.g. Zener diodes, '
            'tunnel FETs, leakage of heavily doped junctions.',
    description='Hurkx et al. 1992 local model R_bb = A D (E / 1 V/m)^P exp(-B / E), D = (N P - n_i^2 gamma) / ((N '
                '+ n_i)(P + n_i)) (gamma: Fermi-Dirac degeneracy, 1 for Boltzmann), so it generates (D < 0) where '
                'the carriers are depleted under reverse bias and recombines under forward bias, 0 at equilibrium. '
                'Edge-based like impact_ionization: per face between two free semiconductor cells of the selection, '
                'E = |psi_hi - psi_lo| / the centre distance, each cell takes half the edge volume with its own D; in '
                'Newton with the exact Jacobian. Exact for fields along a grid axis; a diagonal field counts its x '
                'and y components separately (h(E_x) + h(E_y) < h(|E|): low). Local model: no tunnelling path '
                'integral, no trap-assisted tunnelling. The recombination field shows the net rate. Tensor meshes '
                'only.',
    apply=_apply_tunneling, grids=(TENSOR_MESH,))
