"""Gas inputs shared by the gas-film features (squeeze_film_damping of the solids and the membrane, slide_film_damping
of the solids): the Params of the gas state and of a perforated plate, their evaluation (film_gas_state) and their
checks (film_gas_issues). Imports like model.definition_helpers."""
from dataclasses import replace

from ..fem.gas_film import HOLE_KNUDSEN_LIMIT, HOLE_PATTERNS, mean_free_path, perforation_leak
from ..fem.squeeze_film import VEIJOLA_KNUDSEN_LIMIT, effective_viscosity
from .definition_helpers import (AMBIENT_PRESSURE_PARAM, FILM_GAP_PARAM, GAS_SLIP_PARAM, GAS_VISCOSITY_PARAM,
                                 MEAN_FREE_PATH_PARAM)
from .expressions import ExpressionError, evaluate_scalar
from .schema import Issue, Param

FREE_PATH_SOURCES = ('value', 'pressure')
# choice Params of the gas-film features (never expressions)
_CHOICES = frozenset({'slip', 'mean_free_path_source', 'perforation', 'vents', 'gap_side', 'film_model', 'slide_model',
                      'face_normals'})
_AIR_MOLAR_MASS = 0.02897   # kg/mol, dry air
FREE_PATH_SOURCE_PARAM = Param(
    'mean_free_path_source', 'choice', 'value', label='Mean free path from', choices=FREE_PATH_SOURCES,
    choice_labels=(('value', 'Given value'), ('pressure', 'Gas pressure and temperature')),
    help='value: mean_free_path as given (does not follow ambient_pressure); pressure: (viscosity / p_a) sqrt(pi R T / '
         '(2 M)) from ambient_pressure > 0, gas_temperature and gas_molar_mass (air at 293 K, 101325 Pa: 66e-9 m), '
         'mean_free_path is then not read. Use it for a pressure sweep.',
    tip='Given value: the mean free path below is used as it is.\n\nGas pressure and temperature: it is computed, so a '
        'sweep of the pressure changes it too.')
GAS_TEMPERATURE_PARAM = Param(
    'gas_temperature', 'float', 293.15, label='Gas temperature', unit='K', min=0.0, min_exclusive=True,
    help='T of the gas: the mean free path (mean_free_path_source pressure), free-molecular models and gas density; it '
         'does not change viscosity.',
    tip='Temperature of the gas, used for the mean free path, the density and the low-pressure models.')
GAS_MOLAR_MASS_PARAM = Param(
    'gas_molar_mass', 'float', _AIR_MOLAR_MASS, label='Gas molar mass', unit='kg/mol', min=0.0, min_exclusive=True,
    help='M of the gas (air 0.02897, N2 0.02801, He 0.0040026), read as gas_temperature.',
    tip='Molar mass of the gas: air 0.029, nitrogen 0.028, helium 0.004 kg/mol.')
GIVEN_FREE_PATH_PARAM = replace(MEAN_FREE_PATH_PARAM, visible_if=(('mean_free_path_source', ('value',)),),
                                help=MEAN_FREE_PATH_PARAM.help + ' Read with mean_free_path_source value.')
GAS_STATE_PARAMS = (FREE_PATH_SOURCE_PARAM, GAS_TEMPERATURE_PARAM, GAS_MOLAR_MASS_PARAM)

_PERFORATED = (('perforation', HOLE_PATTERNS),)
PERFORATION_PARAMS = (
    Param('perforation', 'choice', 'none', label='Etch holes', choices=('none',) + HOLE_PATTERNS,
          choice_labels=(('none', 'None'), ('square', 'Square pattern'), ('hexagonal', 'Hexagonal pattern')),
          help='Regular round etch holes through the plate that are NOT drawn (drawn holes: vented rims, none here). '
               'The film then loses g p per area, 1 / g = A_c (R_film + R_hole): R_film the radial flow to the holes, '
               'R_hole slip flow through them incl. the end correction (Bao 2003), A_c = pitch^2 (square) or 0.866 '
               'pitch^2 (hexagonal). Assumed: ambient pressure behind the plate, no gas inertia or compression in the '
               'holes, many holes across the film. The plate keeps its full mass and stiffness: scale density '
               'and modulus.',
          tip='Small release holes spread over the plate that you do not draw. The gas escapes through them, which '
              'lowers the damping strongly.\n\nThe drawn plate has no holes, so lower its density yourself.'),
    Param('hole_radius', 'float', 1e-6, label='Hole radius', unit='m', min=0.0, min_exclusive=True,
          visible_if=_PERFORATED, help='Radius r_0 of the round holes (perforation).', tip='Radius of one hole.'),
    Param('hole_pitch', 'float', 10e-6, label='Hole pitch', unit='m', min=0.0, min_exclusive=True,
          visible_if=_PERFORATED, help='Centre distance of neighbouring holes, > 2 hole_radius (perforation).',
          tip='Distance between the centres of neighbouring holes.'),
    Param('plate_thickness', 'float', 2e-6, label='Hole length', unit='m', min=0.0, min_exclusive=True,
          visible_if=_PERFORATED, help='Length h of the holes = plate thickness (perforation).',
          tip='Thickness of the perforated plate.'),
)
SQUEEZE_FILM_GAS_STATE_PARAMS = (FILM_GAP_PARAM, GAS_VISCOSITY_PARAM, AMBIENT_PRESSURE_PARAM, GAS_SLIP_PARAM,
                                 GIVEN_FREE_PATH_PARAM, *GAS_STATE_PARAMS, *PERFORATION_PARAMS)


def free_path(values) -> float:
    """Mean free path [m] of evaluated feature values (mean_free_path_source); ValueError at pressure 0."""
    if values['mean_free_path_source'] == 'value':
        return float(values['mean_free_path'])
    if not values['ambient_pressure'] > 0.0:
        raise ValueError('mean_free_path_source pressure needs ambient_pressure > 0')
    return mean_free_path(values['viscosity'], values['ambient_pressure'], values['gas_temperature'],
                          values['gas_molar_mass'])


def film_gas_state(values) -> dict:
    """{'ambient_pressure' (None: incompressible), 'mean_free_path' [m], 'leak' [m / (Pa s)]} of the evaluated values of
    a squeeze-film feature."""
    path = free_path(values)
    leak = 0.0
    if values['perforation'] != 'none':
        leak = perforation_leak(
            values['hole_radius'], values['hole_pitch'], values['plate_thickness'], values['gap'], values['viscosity'],
            effective_viscosity(values['viscosity'], values['gap'], path, values['slip']),
            path if values['slip'] != 'none' else 0.0, values['perforation'])
    return {'ambient_pressure': values['ambient_pressure'] if values['ambient_pressure'] > 0.0 else None,
            'mean_free_path': path, 'leak': leak}


def plain_values(values, parameters) -> dict:
    """values with the numbers evaluated over the parameters (None where an expression needs more)."""
    result = {}
    for name, value in values.items():
        if name in _CHOICES:
            result[name] = value
            continue
        try:
            result[name] = evaluate_scalar(value, parameters)
        except ExpressionError:
            result[name] = None
    return result


def free_path_issues(numbers, path) -> list:
    """Error for a mean free path from a pressure of 0."""
    if (numbers.get('mean_free_path_source') == 'pressure' and numbers.get('ambient_pressure') is not None
            and not numbers['ambient_pressure'] > 0.0):
        return [Issue('error', path, 'mean_free_path_source pressure needs ambient_pressure > 0 (0 is the '
                                     'incompressible film, which has no gas pressure): give the pressure or set '
                                     'mean_free_path_source value')]
    return []


def film_gas_issues(numbers, path, closed, reynolds=True) -> list:
    """Checks of a squeeze-film feature's gas values (plain_values): the mean free path, a closed incompressible film,
    the Veijola range and the hole geometry; reynolds False: a free-molecular model (the film rules do not apply)."""
    issues = free_path_issues(numbers, path)
    if issues or not reynolds:
        return issues
    ambient, gap = numbers.get('ambient_pressure'), numbers.get('gap')
    perforated = numbers.get('perforation') not in (None, 'none')
    if closed and not perforated and ambient is not None and not ambient > 0.0:
        issues.append(Issue('error', path, 'vents none with ambient_pressure 0 is a closed incompressible film: the '
                                           'gas cannot move, the pressure solve is singular; vent the rim or set the '
                                           'ambient pressure'))
    names = ('viscosity', 'ambient_pressure', 'gas_temperature', 'gas_molar_mass')
    if numbers.get('mean_free_path_source') == 'pressure':
        known = all(numbers.get(name) is not None and numbers[name] > 0.0 for name in names)
        path_length = free_path(numbers) if known else None
    else:
        path_length = numbers.get('mean_free_path')
    if numbers.get('slip') != 'veijola':
        path_length = None
    if path_length is not None and gap and path_length / gap > VEIJOLA_KNUDSEN_LIMIT:
        issues.append(Issue('warning', path, f'Knudsen number {path_length / gap:.4g} lies beyond the Veijola slip fit '
                                             f'(0 <= Kn <= {VEIJOLA_KNUDSEN_LIMIT:g}): the damping is extrapolated'))
    if perforated:
        radius, pitch = numbers.get('hole_radius'), numbers.get('hole_pitch')
        if radius is not None and pitch is not None and not pitch > 2.0 * radius:
            issues.append(Issue('error', path, f'hole_pitch {pitch:.4g} m is not above the hole diameter '
                                               f'{2.0 * radius:.4g} m: the holes overlap'))
        if radius and path_length is not None and path_length / radius > HOLE_KNUDSEN_LIMIT:
            issues.append(Issue('warning', path, f'the mean free path {path_length:.4g} m is above the hole radius '
                                                 f'{radius:.4g} m: the slip flow in the holes (good to ~0.1 of the '
                                                 'radius) is an estimate there and overstates their resistance'))
    return issues
