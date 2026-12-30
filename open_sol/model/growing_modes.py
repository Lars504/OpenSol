"""What a run says about computed resonances with Q < 0 (amplitude growing in time) in a model without gain.

Such a sign is an error of size 1 / |Q| in 1 / Q: of the absorbing layer and the mesh where the solve knows its own
rounding (em: |Q| < q_limit), else of rounding too. The same error sits in every other Q of the solve, so one of |Q| / 10
or more is uncertain by 10 % or more. Two cases do not say that:
- a mode that lives in the absorbing layer (IN_LAYER of its energy) is an artefact of the layer: its error is its own;
- |Q| >= LOSSLESS_Q everywhere in a solve without a finite positive Q to doubt, or in a periodic unit cell, whose waves
  below the light line have no loss at all: lossless within the accuracy of the solve, an info line. Measured on a unit
  cell of a photonic crystal beam with absorbing layers: Q = -7.6e6 on a 40 nm grid, 2.8e5 on coarse linear tetrahedra.
Gain in this program is a gain feature, or a value below a soft range that starts at 0 (a negative damping, an active
surface), run with model_check 'warning'; that override has its own warning."""
import math

from ..core.model_check import WARNING
from .conservation import CHECKS, GAIN_FEATURES
from .schema import soft_range_problem

LOSSLESS_Q = 1.0 / CHECKS['resonance_q_positive'][0]   # 1e6
IN_LAYER = 0.1             # pml_fraction above which a mode is one of the absorbing layer
SHARED_ERROR = 0.1         # relative error of another Q worth naming it
_MOST_NAMED = 6


def growing_line(session, name, resonances, decaying):
    """(level, text) for the resonances of an eigen solve of physics `name`, or None: none grows, or the model has gain.
    decaying(q, limit): whether |Q| is a decay the solve can tell from none (study._is_decay)."""
    computed = [(number, resonance) for number, resonance in enumerate(resonances, 1)
                if resonance.q_factor is not None and math.isfinite(resonance.q_factor)
                and decaying(abs(resonance.q_factor), getattr(resonance, 'q_limit', math.nan))]
    growing = [entry for entry in computed if entry[1].q_factor < 0.0]
    if not growing or has_gain(session, name):
        return None
    inside = [entry for entry in growing if _layer_share(entry[1]) <= IN_LAYER]
    if not inside:
        return 'warning', (f'{_named(growing)}: a negative Q is a mode that grows in time, not physical without gain. '
                           f'{_layer_share(growing[0][1]):.0%} of the energy of number {growing[0][0]} lies in the '
                           'absorbing layer: a mode of the layer, not of the structure. The other resonances are not '
                           'touched by it.')
    least = min(abs(resonance.q_factor) for _, resonance in inside)
    doubtful = [entry for entry in computed if entry[1].q_factor >= SHARED_ERROR * least]
    if least >= LOSSLESS_Q and (not doubtful or _periodic(session, name)):
        return 'info', (f'{_named(inside)}: lossless within the accuracy of the solve. The sign of so large a Q is an '
                        'error of the mesh, the absorbing layer or rounding; a Q above about '
                        f'{SHARED_ERROR * least:.0e} cannot be told from no loss here.')
    text = (f'{_named(inside)}: a negative Q is a mode that grows in time, not physical without gain. {_cause(inside)} '
            f'It can be as large in the other resonances of this solve: a Q of {least:.2g} or more is then no computed '
            f'loss, one of {SHARED_ERROR * least:.2g} is uncertain by about {SHARED_ERROR:.0%}')
    return 'warning', text + (f' (here {_named(doubtful)}).' if doubtful else '.')


def has_gain(session, name) -> bool:
    """Whether something in the model of physics `name` feeds energy into its waves (module header)."""
    spec, registry, parameters = session.spec, session.context.registry, session.context.parameters
    physics = next(entry for entry in spec.physics if entry.name == name)
    if any(feature.enabled and feature.type in GAIN_FEATURES for feature in physics.features):
        return True
    if spec.solver_defaults.model_check != WARNING:   # a value below its soft range has been refused
        return False
    physics_type = registry.physics_type(physics.type)
    pairs = [(physics_type.material_properties, material.properties) for material in spec.materials]
    pairs.append((physics_type.settings, physics.settings))
    pairs += [(physics_type.feature_type(feature.type).params, feature.params) for feature in physics.features
              if feature.enabled]
    return any(param.soft_min == 0.0 and isinstance(values, dict)
               and soft_range_problem(param, values.get(param.name), parameters) is not None
               for params, values in pairs for param in params)


def _layer_share(resonance) -> float:
    share = getattr(resonance, 'pml_fraction', 0.0)
    return float(share) if share is not None and math.isfinite(share) else 0.0


def _periodic(session, name) -> bool:
    settings = next(entry.settings for entry in session.spec.physics if entry.name == name)
    return any(key.startswith('bc_') and value == 'periodic' for key, value in settings.items())


def _named(entries) -> str:
    texts = [f'resonance {number} (Q = {resonance.q_factor:.3g})' for number, resonance in entries[:_MOST_NAMED]]
    more = len(entries) - len(texts)
    return ', '.join(texts) + (f' and {more} more' if more > 0 else '')


def _cause(entries) -> str:
    """Where the error comes from, for the resonances `entries`."""
    if not hasattr(entries[0][1], 'pml_fraction'):
        return ('Without gain, a flow or a rotation that feeds the wave this is an error of the mesh or of rounding: '
                'refine the mesh and compare.')
    if math.isnan(getattr(entries[0][1], 'q_limit', math.nan)):
        return ('It is an error of the mesh, the absorbing layer or rounding: refine the mesh, take more layer cells '
                '(pml_cells) or more room before the layer, and compare.')
    return ('Rounding is ruled out (it is far smaller), so it is an error of the mesh or the absorbing layer: refine '
            'the mesh, take more layer cells (pml_cells) or more room before the layer, and compare.')
