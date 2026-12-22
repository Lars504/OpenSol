"""End stops and return spring of a dynamic moving band in the model layer (moving_band, linear_moving_band of
magnetic_fields_transient, sliding_interface and linear_sliding_interface of magnetic_fields_transient_3d; mechanics:
band_travel.py): their Params, validation, solver keywords, scalar names, result entries and texts, for the angle of a
rotor and the displacement of a linear mover."""
from ...model.schema import Issue, Param
from .band_travel import travel_problems

_VISIBLE = (('motion', ('dynamic',)),)
_KEYS = ('lower_stop', 'upper_stop', 'restitution', 'spring_stiffness', 'spring_preload')
_NONE = (None, 0, 0.0, '0', '0.0')   # raw values that ask for nothing


def travel_params(linear, three_d=False) -> tuple:
    """The Params of _KEYS: positions [m] and forces of a linear mover, else angles [deg] and torques; three_d: a 3D
    mover or rotor (its sense of rotation named by its axis; no tolerance Param)."""
    place, unit, force_unit, stiffness_unit = (('position', 'm', 'N', 'N/m') if linear
                                               else ('angle', 'deg', 'N m', 'N m/rad'))
    force, load, coordinate = ('force', 'load_force', 'x') if linear else ('torque', 'load_torque', 'theta')
    what, plus, minus = (('mover', '+direction', '-direction') if linear
                         else ('rotor', 'counter-clockwise', 'clockwise'))
    whole = 'for the same length and thickness as the mass' if linear else 'of the whole rotor'
    rest = f'the {place}_tolerance'
    if three_d and linear:
        whole, rest = 'of the whole machine, as the mass', '1e-12 m'
    elif three_d:
        plus, minus, rest = 'positive rotation about +axis', 'negative rotation about +axis', '1e-10 rad'
    return (
        Param('lower_stop', 'float', None, label='Lower end stop', unit=unit, optional=True, visible_if=_VISIBLE,
              help=f'Smallest {place} of the {what} (counted from the meshed place, as the initial {place}): an impact '
                   f'reverses the speed times restitution; at rest the stop holds the {what} while the net {force} '
                   'presses on it and never pulls. None: no lower stop.',
              tip=f'The {what} cannot move below this {place}, measured from where it is drawn. Leave empty for no '
                  'stop.'),
        Param('upper_stop', 'float', None, label='Upper end stop', unit=unit, optional=True, visible_if=_VISIBLE,
              help=f'Largest {place} of the {what}, as lower_stop. None: no upper stop.',
              tip=f'The {what} cannot move above this {place}, measured from where it is drawn. Leave empty for no '
                  'stop.'),
        Param('restitution', 'float', 0.0, label='Bounce at the stops', unit='1', min=0.0, max=1.0,
              visible_if=_VISIBLE,
              help='Coefficient of restitution e of both stops: speed after an impact = -e x speed before, loss (1 - '
                   f'e^2) x kinetic energy; 0 = no bounce, 1 = elastic. Rebounds smaller than {rest} end in rest.',
              tip='Rebound speed divided by impact speed.\n\n- 0: stays on the stop\n- 1: bounces back without loss'),
        Param('spring_stiffness', 'float', 0.0, label='Return spring stiffness', unit=stiffness_unit, min=0.0,
              visible_if=_VISIBLE,
              help=f'k of the spring {force} -(spring_preload + k {coordinate}) on the {what} ({coordinate} its '
                   f'{place}{"" if linear else " in rad"} from the meshed place), {whole}. Prefer it to a spring in '
                   f'{load}: its energy is reported and its oscillation is not damped by the time step.',
              tip=f'Return {force} gained per unit of travel; 0 for no spring.'),
        Param('spring_preload', 'float', 0.0, label='Return spring preload', unit=force_unit, visible_if=_VISIBLE,
              help=f'Spring {force} at {coordinate} = 0 (the meshed place), > 0 towards {minus}, < 0 towards {plus}. A '
                   f'spring that presses with P on a stop at s: spring_preload = P - spring_stiffness x s. '
                   'Without stiffness: a constant '
                   f'{force}.',
              tip=f'Return {force} at the drawn place; positive pushes towards smaller {place}s.'),
    )


def has_travel(feature) -> bool:
    """The band feature's stops or spring are set (raw spec values: the build, the scalar names and the results agree
    on it before any expression is evaluated) and its motion is dynamic."""
    params = feature.params
    return params.get('motion') == 'dynamic' and (
        any(params.get(key) is not None for key in _KEYS[:2])
        or any(params.get(key) not in _NONE for key in _KEYS[3:]))


def travel_keywords(feature, values) -> dict:
    """{'travel': the solver's keyword (the settings of band_travel.mover_travel)} of a band with stops or a spring,
    else {}."""
    return {'travel': {key: values[key] for key in _KEYS}} if has_travel(feature) else {}


def travel_issues(path, feature, values, linear) -> list:
    """Errors of the stops, restitution and spring of a dynamic band (literal values), and a warning when a restitution
    has no stop."""
    params = feature.params
    if params.get('motion') != 'dynamic':
        return []
    issues = []
    unset = [key for key in _KEYS[:2] if params.get(key) is None]
    if len(unset) == 2 and params.get('restitution') not in _NONE:
        issues.append(Issue('warning', path, 'restitution has no effect without a lower_stop or upper_stop'))
    start_key, unit = ('initial_position', 'm') if linear else ('initial_angle', 'deg')
    numbers = {key: values.get(key) for key in (start_key, *_KEYS)}
    if has_travel(feature) and all(isinstance(value, (int, float)) for key, value in numbers.items()
                                   if key not in unset):   # (a value that does not resolve is reported on its own)
        start = numbers.pop(start_key)
        issues.extend(Issue('error', path, text) for text in travel_problems(start, **numbers, unit=unit))
    return issues


def travel_scalar_names(feature, linear) -> tuple:
    """The scalars a band with stops or a spring adds (without the feature prefix)."""
    if not has_travel(feature):
        return ()
    return ('spring_energy', 'impact_loss', 'motion_dissipation', 'impacts',
            'contact_force' if linear else 'contact_torque')


def add_travel_result(result, band) -> dict:
    """The 'xy' result of a band with stops or a spring gains the stop's reaction (series) and its energies [J]."""
    if band.travel is not None:
        result['series'][band.contact_name] = list(band.contacts)
        result['series_units'][band.contact_name] = 'N' if band.linear else 'N m'
        result.update(spring_energy=band.travel.spring_energy(band.theta), impact_loss=band.impact_loss,
                      motion_dissipation=band.motion_dissipation, impacts=band.impacts)
    return result


TRAVEL_SCALARS_HELP = (
    'with end stops or a return spring also <band>_spring_energy (work put into the spring from the meshed place), '
    '_impact_loss (kinetic energy lost at the stops), _motion_dissipation [J] (= mechanical_work - kinetic, spring '
    'energy changes - friction - load - impact_loss: the time-step error of the motion, first order in time_step), '
    '_impacts (count) and _contact_torque [N m] / _contact_force [N] (reaction of the stop the mover rests on at the '
    'latest step, 0 off the stops)')
TRAVEL_DESCRIPTION = (
    ' End stops and return spring (motion dynamic): lower_stop / upper_stop limit the travel (positions from the '
    'meshed place), restitution sets the bounce (0: none), the spring pushes with -(spring_preload + spring_stiffness '
    'x displacement). Impacts are found inside the time step, so the position never passes a stop; a mover at rest on '
    'a stop stays while the net force presses it there and leaves when that turns away; the reaction is the series '
    '<feature> contact_force / contact_torque. With a stop or spring set the motion inside a step is integrated '
    'exactly for a constant force (second order otherwise) and not by backward Euler, with the magnetic force of '
    'the step end: a smoothly changing force acts about half a step early, and the impact and release times err by up '
    'to about time_step / 2. Keep time_step below twice inertia / drag coefficient where eddy currents brake the '
    'mover, else its speed rings from step to step. A stop is mechanical only: it has no magnetic effect.')
LINEAR_TRAVEL_LIMITS = (
    ' What the stops do not cover: everything on the mover\'s side of the strip slides rigidly and the strip keeps its '
    'height, so only a force from the overlap across the strip can be modelled (a plunger entering a bore or a pole '
    'ring, an armature sliding past poles). A flat-faced plunger or a clapper armature whose working gap closes along '
    'the motion needs a mesh of that gap that shrinks to zero: not available. A residual gap (a non-magnetic shim) '
    'does not change that here, because fixed iron facing the end of the mover would lie on the mover\'s side of the '
    'strip and slide with it; take such a force from magnetostatic solutions at several gaps down to the shim '
    'thickness. A single plunger needs a period longer than its length plus the travel plus several gap heights, or '
    'its images act on the stator.')
