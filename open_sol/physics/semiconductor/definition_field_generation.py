"""Model-layer features of the field-driven generation terms of drift_diffusion: impact_ionization (avalanche
generation) and band_to_band_tunneling (Hurkx or Kane), edge-based on tensor meshes and element-based on triangles, and
trap_assisted_tunneling (Hurkx field enhancement of SRH, tensor meshes); imported by definition.py."""
from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import FeatureType, Param
from .carrier_models import (CHYNOWETH, HURKX_MODEL, HURKX_SILICON, HURKX_TUNNELING_MASS, IMPACT_MODELS, KANE_MODEL,
                             KANE_SILICON, OKUTO_CROWELL, TUNNELING_MODELS, VAN_OVERSTRAETEN, VAN_OVERSTRAETEN_SILICON,
                             kane_tunneling_parameters)

TRAP_TUNNELING_FEATURE_TYPE = 'trap_assisted_tunneling'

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


def given_coefficients(values):
    """(a_n, b_n, a_p, b_p) of the resolved params; None: all silicon defaults, or a model without coefficients."""
    if values['model'] not in _COEFFICIENT_MODELS:
        return None
    given = tuple(values[name] for name, _, _, _ in _COEFFICIENTS)
    return None if all(value is None for value in given) else given


def _apply_impact(ctx, solver, feature_spec, values, selection):
    solver.set_impact_ionization(ctx.domain_mask(selection.entities), values['model'], given_coefficients(values))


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
    description='G_ii = (alpha_n(E) |J_n| + alpha_p(E) |J_p|) / q. Tensor meshes (2D and 3D), edge-based: on every '
                'face between two free semiconductor cells of the selection (contact cells excluded, so the contact '
                'currents stay exact face sums), alpha of the field along the face E = |psi_hi - psi_lo| / the centre '
                'distance and J the SG face current, over the edge volume (centre distance x face area), half to each '
                'cell. The faces of each axis tile the window once, so the rate is exact for currents along a grid '
                'axis and up to sqrt 2 (3D: sqrt 3) high for diagonal ones; outer cells and cells next to contacts get '
                'half their edge volume. Triangle (and tetrahedron) meshes, element-based: per semiconductor '
                'element of the selection '
                'alpha(|E_K|) |J_K| with E_K the exact P1 field and J_K the element current vector of its three SG '
                'edge currents (exact for uniform fields and currents in any direction), lumped to its corner nodes '
                'by their control-volume shares (nodes held by a contact take none). In Newton with the exact Jacobian '
                '(it couples both carriers of the neighbouring cells / element nodes). The recombination field shows '
                'the net rate (minus G_ii). Breakdown itself (M -> infinity) has no steady state: Newton then fails; '
                'ramp the bias (max_bias_step) and stop below it; above it: geiger_mode.',
    apply=_apply_impact, grids=(TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH))


def _apply_tunneling(ctx, solver, feature_spec, values, selection):
    if values['model'] == KANE_MODEL:
        prefactor, field, power = kane_tunneling_parameters(values['kane_prefactor'], values['kane_field'],
                                                            values['kane_band_gap'])
    else:
        prefactor, field, power = values['prefactor'], values['characteristic_field'], values['field_exponent']
    solver.set_band_to_band_tunneling(ctx.domain_mask(selection.entities), prefactor, field, power)


_HURKX_ONLY = (('model', (HURKX_MODEL,)),)
_KANE_ONLY = (('model', (KANE_MODEL,)),)

TUNNELING_FEATURE = FeatureType(
    'band_to_band_tunneling', 'Band-to-band tunnelling', 'domain_condition', 'domain',
    params=(Param('model', 'choice', HURKX_MODEL, label='Model', choices=TUNNELING_MODELS,
                  choice_labels=((HURKX_MODEL, 'Hurkx (A, B, P)'), (KANE_MODEL, 'Kane (band gap scaled)')),
                  help="'hurkx': R = A D (E / 1 V/m)^P exp(-B / E) with its own A, B, P. 'kane': R = A_K D E^2 / "
                       'sqrt(E_g) exp(-B_K E_g^1.5 / E) (E_g in eV), i.e. Hurkx with P = 2, A = A_K / sqrt(E_g), B = '
                       'B_K E_g^1.5.',
                  tip='Which local band-to-band tunnelling formula to use.'),
            Param('prefactor', 'float', HURKX_SILICON[0], label='Prefactor A', unit='1/(m^3 s)', min=0.0,
                  visible_if=_HURKX_ONLY,
                  help='A of R = A D (E / 1 V/m)^P exp(-B / E); silicon (Hurkx et al. 1992) 4e14 cm^-3 s^-1 at (E / '
                       '1 V/cm)^2.5 = 4e15 in SI with E in V/m.',
                  tip='Strength of the tunnelling generation.'),
            Param('characteristic_field', 'float', HURKX_SILICON[1], label='Characteristic field B', unit='V/m',
                  min=0.0, min_exclusive=True, visible_if=_HURKX_ONLY,
                  help='B of exp(-B / E); silicon 1.9e9 V/m (1.9e7 V/cm). Tunnelling matters once E reaches ~B / 30 '
                       '(~6e7 V/m in silicon: junctions doped above ~1e24 1/m^3).',
                  tip='Field scale of the tunnelling; the rate switches on steeply near a few percent of it.'),
            Param('field_exponent', 'float', HURKX_SILICON[2], label='Field exponent P', unit='1', min=0.0,
                  visible_if=_HURKX_ONLY,
                  help='P of (E / 1 V/m)^P: 2.5 for indirect (phonon-assisted) silicon, 2 for direct gaps.',
                  tip='Power of the field in the tunnelling rate; 2.5 for silicon.'),
            Param('kane_prefactor', 'float', KANE_SILICON[0], label='Kane prefactor A_K', unit='eV^0.5/(m s V^2)',
                  min=0.0, visible_if=_KANE_ONLY,
                  help='A_K of R = A_K D E^2 / sqrt(E_g) exp(-B_K E_g^1.5 / E); silicon 3.5e21 eV^0.5 cm^-1 s^-1 V^-2 '
                       '= 3.5e23 in SI with E in V/m.',
                  tip='Strength of the Kane tunnelling generation.'),
            Param('kane_field', 'float', KANE_SILICON[1], label='Kane field B_K', unit='V/(m eV^1.5)', min=0.0,
                  min_exclusive=True, visible_if=_KANE_ONLY,
                  help='B_K of exp(-B_K E_g^1.5 / E); silicon 2.25e7 V cm^-1 eV^-1.5 = 2.25e9 V m^-1 eV^-1.5.',
                  tip='Field scale of the Kane tunnelling per eV^1.5 of band gap.'),
            Param('kane_band_gap', 'float', KANE_SILICON[2], label='Tunnelling band gap E_g', unit='eV', min=0.0,
                  min_exclusive=True, visible_if=_KANE_ONLY,
                  help='E_g of the selection in the Kane formula (a feature value, not the material band_gap: one '
                       'Kane feature per material); silicon 1.12 eV.',
                  tip='Band gap of the tunnelling material.')),
    summary='Band-to-band (Zener) tunnelling generation in strong junction fields (Hurkx or Kane model), e.g. Zener '
            'diodes, tunnel FETs, leakage of heavily doped junctions.',
    description='Local model R_bb = A D (E / 1 V/m)^P exp(-B / E), D = (N P - n_i^2 gamma) / ((N + n_i)(P + n_i)) '
                '(gamma: Fermi-Dirac degeneracy, 1 for Boltzmann), so it generates (D < 0) where the carriers are '
                'depleted under reverse bias and recombines under forward bias, 0 at equilibrium: Hurkx et al. 1992 '
                'with its own A, B, P, or Kane with P = 2, A = A_K / sqrt(E_g), B = B_K E_g^1.5 (the same D factor, '
                'so it too vanishes at equilibrium). Tensor meshes (2D and 3D), edge-based like impact_ionization: per '
                'face between two free semiconductor cells of the selection, E = |psi_hi - psi_lo| / the centre '
                'distance, each cell takes half the edge volume with its own D; exact for fields along a grid axis, a '
                'diagonal field counts its axis components separately (h(E_x) + h(E_y) < h(|E|): low). Triangle '
                'meshes (and tetrahedra), element-based: per semiconductor element of the selection A h(|E_K|) '
                'with the exact P1 field, '
                'times each corner node D and its control-volume share (nodes held by a contact take none): exact for '
                'a uniform field in any direction. In Newton with the exact Jacobian. Local model: no tunnelling path '
                'integral (trap-assisted tunnelling: the trap_assisted_tunneling feature). The recombination field '
                'shows the net rate.',
    apply=_apply_tunneling, grids=(TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH))


def _apply_trap_tunneling(ctx, solver, feature_spec, values, selection):
    solver.set_trap_assisted_tunneling(ctx.domain_mask(selection.entities), values['electron_mass'],
                                       values['hole_mass'])


TRAP_TUNNELING_FEATURE = FeatureType(
    TRAP_TUNNELING_FEATURE_TYPE, 'Trap-assisted tunnelling', 'domain_condition', 'domain',
    params=(Param('electron_mass', 'float', HURKX_TUNNELING_MASS, label='Electron tunnelling mass', unit='m_0',
                  min=0.0, min_exclusive=True,
                  help='m*_n / m_0 of F_Gamma = sqrt(24 m* (kT)^3) / (q hbar); 0.25 for silicon (Hurkx et al. 1992): '
                       'F_Gamma = 3.7e7 V/m at 300 K.',
                  tip='Effective mass of the electrons tunnelling into the trap.'),
            Param('hole_mass', 'float', HURKX_TUNNELING_MASS, label='Hole tunnelling mass', unit='m_0', min=0.0,
                  min_exclusive=True,
                  help='m*_p / m_0; 0.25 for silicon.',
                  tip='Effective mass of the holes tunnelling into the trap.')),
    summary='Field-enhanced SRH: carriers tunnel into mid-gap traps in strong fields (Hurkx model), raising the '
            'reverse leakage of junctions before band-to-band tunnelling sets in.',
    description='Hurkx, Klaassen and Knuvers 1992: in the SRH term the lifetimes become tau_n / (1 + Gamma_n), tau_p / '
                '(1 + Gamma_p), Gamma = 2 sqrt(3 pi) (|E| / F_Gamma) exp((|E| / F_Gamma)^2), F_Gamma = sqrt(24 m* '
                '(kT)^3) / (q hbar) (the closed form, valid while |E| stays below a few F_Gamma; its exp argument is '
                'clipped at 200). Per free semiconductor cell of the selection (contact cells excluded), |E| is the '
                'magnitude of the cell-centred gradient of psi: per axis the mean of the face fields V_T du / centre '
                'distance of the cell over all its faces, insulator and contact neighbours included (central '
                'differences inside, one-sided at the window edge; exact for a linear potential); in Newton with the '
                "exact Jacobian (the neighbours' potentials enter). Zero at equilibrium like SRH; the recombination "
                'field includes it. Radiative and Auger terms are unchanged. Tensor meshes (2D and 3D) only.',
    apply=_apply_trap_tunneling, grids=(TENSOR_MESH,))


