"""Model-layer vocabulary of the 'core_loss' feature shared by magnetic_fields_ac (tensor, triangles),
magnetic_fields_ac_3d, magnetic_fields_transient and magnetic_fields_transient_3d: Steinmetz / iGSE / Bertotti
iron-loss densities (core_loss.py) over the selected domains as the q_core field, per-feature scalars and a table
result. Imports no cupy."""
from ...model.schema import FeatureType, Issue, Param, feature_path
from .core_loss import CORE_LOSS_COMPONENTS, CORE_LOSS_MODELS, CoreLossParameters

CORE_LOSS_FEATURE = 'core_loss'
CORE_LOSS_PERIOD = 0.02   # s, default window of the transient types
CORE_LOSS_RESULT_COLUMNS = ('loss', *(f'{component}_loss' for component in CORE_LOSS_COMPONENTS))
_BERTOTTI = (('model', ('bertotti',)),)
_MODEL_LABELS = (('steinmetz', 'Steinmetz (amplitude and frequency)'),
                 ('igse', 'Improved generalised Steinmetz (waveform)'),
                 ('bertotti', 'Bertotti (hysteresis, classical and excess)'))


def _params(time_domain):
    params = [
        Param('model', 'choice', 'bertotti', label='Loss model', choices=CORE_LOSS_MODELS, choice_labels=_MODEL_LABELS,
              help="'steinmetz': p = k_h f^alpha B^beta; 'igse': the improved generalised Steinmetz equation k_i "
                   '|dB/dt|^alpha dB_pp^(beta - alpha) averaged over the period (equal to steinmetz on a sine along a '
                   "fixed direction, larger where B rotates); 'bertotti': the igse hysteresis term plus classical "
                   'k_c <|dB/dt|^2> / (2 pi^2) and excess k_e <|dB/dt|^1.5> / 8.763, on such a sine k_c f^2 B^2 and '
                   'k_e f^1.5 B^1.5. B is the peak flux density, |dB/dt| the length of the vector rate, so igse and '
                   'bertotti include rotating fields; steinmetz takes the peak only. The rotational hysteresis loss '
                   'near saturation, which falls again in real iron, is overestimated.',
              tip='Which iron-loss formula to use. Bertotti splits the loss into hysteresis, classical eddy-current '
                  'and excess parts. Steinmetz has the hysteresis-like term only and ignores the extra loss of a '
                  'rotating field.'),
        Param('k_h', 'float', 100.0, label='Hysteresis coefficient', unit='W/m^3', min=0.0,
              help='Loss density of the hysteresis (Steinmetz) term at 1 Hz and 1 T peak; electrical steel ~50-200 '
                   '(with alpha ~1, beta ~2), ferrites much lower at alpha ~1.3-1.6, beta ~2.5.',
              tip='Hysteresis loss per volume at 1 hertz and 1 tesla peak.'),
        Param('alpha', 'float', 1.0, label='Frequency exponent', unit='1', min=0.0,
              help='Steinmetz frequency exponent alpha (also the |dB/dt| exponent of igse). 0: the loss depends on '
                   'the peak flux density alone, k_h B^beta, neither on the frequency nor on the waveform.',
              tip='How fast the hysteresis loss grows with frequency; 1 for classic steel data.'),
        Param('beta', 'float', 2.0, label='Flux density exponent', unit='1', min=0.0, min_exclusive=True,
              help='Steinmetz flux-density exponent beta.',
              tip='How fast the hysteresis loss grows with the flux density; about 2 for steel.'),
        Param('k_c', 'float', 0.0, label='Classical eddy coefficient', unit='W/m^3', min=0.0, visible_if=_BERTOTTI,
              help='Classical (lamination eddy-current) term at 1 Hz and 1 T: k_c = pi^2 sigma d^2 / 6 for sheets of '
                   'thickness d (0.35 mm steel, sigma 2e6: ~0.4). Not the field solve\'s own eddy currents: keep '
                   'sigma_dc 0 in laminated cores, else that loss counts twice.',
              tip='Eddy-current loss inside the laminations per volume at 1 hertz and 1 tesla.'),
        Param('k_e', 'float', 0.0, label='Excess loss coefficient', unit='W/m^3', min=0.0, visible_if=_BERTOTTI,
              help='Excess (anomalous) term at 1 Hz and 1 T peak (steel ~0.5-2).',
              tip='Extra (anomalous) loss per volume at 1 hertz and 1 tesla.'),
    ]
    if time_domain:
        params.append(Param(
            'period', 'float', CORE_LOSS_PERIOD, label='Period', unit='s', min=0.0, min_exclusive=True,
            help='Window of the waveform evaluation: consecutive windows of this length from t = 0 (accumulated step '
                 'time; choose time_step dividing it), each closing with its mean loss density, held until the next '
                 'closes (0 before the first: the start-up window includes the switch-on transient). Set the period '
                 'of the flux in the region (rotor parts: the slip period). A periodic_steady_state study fills the '
                 'windows from its closed period; the 3D type warns when the period is no whole number of repeats of '
                 "the flux, or with 'steinmetz' (frequency 1 / period) more than one.",
              tip='Length of one period of the magnetic field in the core; losses are averaged over it.'))
    return tuple(params)


def core_loss_parameters(values) -> CoreLossParameters:
    """CoreLossParameters of resolved feature values."""
    return CoreLossParameters(values['model'], values['k_h'], values['alpha'], values['beta'], values['k_c'],
                              values['k_e'], values.get('period'))


def _apply(ctx, solver, feature_spec, values, selection):
    return solver.add_core_loss(feature_spec.name, ctx.domain_mask(selection.entities), core_loss_parameters(values))


def _result_maker(loss_unit):
    def result(session, solver, region, feature_spec, options):
        """One table row [feature, loss, hysteresis_loss, classical_loss, excess_loss] of the latest evaluation."""
        units = loss_unit(solver) if callable(loss_unit) else loss_unit
        row = (region.loss, *(region.totals[key] for key in CORE_LOSS_COMPONENTS))
        return {'kind': 'table', 'columns': ['feature', *CORE_LOSS_RESULT_COLUMNS], 'units': ['', *([units] * 4)],
                'rows': [[region.name, *row]], **dict(zip(CORE_LOSS_RESULT_COLUMNS, row))}
    return result


def _validate(vctx, physics_spec, feature_spec, values):
    """Warning for steinmetz / igse with k_c or k_e set (only bertotti uses them)."""
    if values.get('model') != 'bertotti' and any(values.get(name) not in (None, 0, 0.0) for name in ('k_c', 'k_e')):
        return [Issue('warning', feature_path(physics_spec, feature_spec),
                      f"k_c and k_e are used only by model 'bertotti', not '{values.get('model')}'")]
    return []


def core_loss_scalar_names(physics_spec) -> list:
    """<feature>_loss per enabled core_loss feature."""
    return [f'{feature.name}_loss' for feature in physics_spec.features
            if feature.enabled and feature.type == CORE_LOSS_FEATURE]


CORE_LOSS_SCALARS_HELP = ('per enabled core_loss <feature>_loss: its iron loss (hysteresis + classical + excess, as '
                          'its table result)')


def core_loss_feature(grids, time_domain, loss_unit, totals_text, three_d=False) -> FeatureType:
    """The core_loss FeatureType of one physics type: grids, time_domain (waveform windows with a period, else the
    phasor amplitude), loss_unit of the totals (text, or a callable of the solver), the text saying what they cover;
    three_d with time_domain: the 3D element-mean B of magnetic_fields_transient_3d."""
    if time_domain and three_d:
        how = ('From the element-mean B(t) (3 components) of every accepted step (straight between steps) over '
               'consecutive windows of the period: dB_pp the diameter of the B trajectory (largest peak-to-peak of '
               'its projections on 57 directions of a half-sphere grid, refined by parabolas along two great circles: '
               'exact along the axes and multiples of 22.5 deg in the coordinate planes, ~1e-4 .. 1e-3 relative '
               'otherwise), |dB/dt| per step. q_core holds the mean density of the latest closed window per element (0 '
               'before the first). Elements of a rotor or mover of a sliding interface see B in its frame; refused on '
               'moving conductors (their elements see the lab-frame B, not the moving iron\'s), in or beyond the '
               'infinite-element layer and on impedance-boundary conductors (no field).')
    elif time_domain:
        how = ('From the element B(t) of every accepted step (P1: piecewise linear in time) over consecutive windows '
               'of the period: dB_pp the diameter of the B trajectory (largest peak-to-peak of 16 projections, refined '
               'by a parabola: ~1e-4 relative), |dB/dt| per step. q_core holds the mean density of the latest closed '
               'window per element (0 before the first). Rotor elements of a moving band see B in the rotor frame.')
    else:
        how = ('From the B phasor at each quadrature point (tensor cells: the cell B), f the frequency: the '
               'time-domain formulas on its polarisation ellipse, semi-axes a >= b (b = 0: an alternating field, '
               'b = a: a rotating one). steinmetz: B_peak = a only; igse and the bertotti hysteresis: that times '
               'g(alpha); classical k_c f^2 (a^2 + b^2); excess k_e f^1.5 a^1.5 g(1.5), g(p) the mean of |dB/dt|^p '
               'over that of the alternating field of amplitude a (1 at b = 0; at b = a: pi / 2 for p = 1, 1.80 for '
               'p = 1.5, 2 for p = 2). Not modelled: the drop of the rotational hysteresis loss near saturation (the '
               'vector Jiles-Atherton model of the transient types has it). Recomputed after every solve.')
    description = (
        'Iron (core) loss of the selected domains as a post-process (it does not change the field: no loss enters '
        "mu or sigma): Steinmetz, iGSE or Bertotti densities with the feature's coefficients (W/m^3 at 1 Hz and 1 T "
        'peak). ' + how + ' The density sums into the q_core field (several core_loss features may not overlap), '
        "which magnetic_heat_core_loss hands to a heat physics. Result 'table': [feature, loss, hysteresis_loss, "
        f'classical_loss, excess_loss] ({totals_text}); scalar <feature>_loss.')
    return FeatureType(CORE_LOSS_FEATURE, 'Core loss (iron loss)', 'domain_condition', 'domain', result_kind='table',
                       params=_params(time_domain),
                       summary='Computes the iron loss of magnetic cores from the flux density with Steinmetz-type '
                               'formulas and reports it as a heat source and a total.',
                       description=description, apply=_apply, result=_result_maker(loss_unit), validate=_validate,
                       grids=tuple(grids))
