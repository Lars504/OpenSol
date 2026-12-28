"""Light that traps vortices on flat superfluid films and on those of 3D solids: the features light_pattern (steady light as a
pattern) and trap_table (where the film holds a vortex, how firmly and for how long)."""
# Runtime: light_pattern.LightPattern, vortex_traps.VortexTraps, in 3D vortex_traps_surface.SurfaceTraps (the physics and what
# is left out: their headers).
import math
from dataclasses import replace

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.mirror import mirror_faces
from ...core.solver_base import ResultNotSolved
from ...model.definition_helpers import element_order
from ...model.schema import OPTOMECHANICAL_STUDIES, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path
from .definition_common import FILM_TYPE_NAME, LIGHT_DRIVE_FEATURE, SURFACE_TYPE_NAME, at_points, enabled
from .definition_vortices import CORE_RADIUS, _table, rim_notes

PATTERN_FEATURE, TRAP_FEATURE = 'light_pattern', 'trap_table'
EXPRESSION, RING, TABLE = 'expression', 'ring', 'table'
AMOUNTS = ('peak_field_squared', 'photon_number', 'stored_energy')     # = light_pattern.AMOUNTS: exactly one is given
_GRIDS, _GRIDS_3D = (TRIANGLE_MESH,), (TETRAHEDRON_MESH,)
FLAT_SCALARS = SURFACE_SCALARS = {
    'trap_depth': 'energy a vortex needs to leave the deepest trap [J], 0 without one (with a trap_table)'}


def _amount(values) -> tuple:
    """(what is wrong or '', (kind, value) of the light)."""
    given = [name for name in AMOUNTS if values[name] is not None]
    if len(given) != 1:
        return (f"needs exactly one of {', '.join(AMOUNTS)}, which say in different ways how strong the light is; "
                f"given: {', '.join(given) or 'none'}"), None
    if given[0] != 'peak_field_squared' and values['frequency_pull'] is None:
        return (f'{given[0]} needs frequency_pull, the shift of the resonance per metre of film: without it nobody '
                'knows how strongly one photon pulls at the film. Take it from an optomechanical_coupling of the '
                'resonator, or give peak_field_squared'), None
    if values['optical_quality'] is not None and values['frequency_pull'] is None:
        return 'optical_quality needs frequency_pull: the stored light is not known without it', None
    return '', (given[0], float(values[given[0]]))


def _shape_problem(values) -> str:
    """What is wrong with the pattern's own parameters; '' for nothing."""
    if 'shape' not in values:                                                # a 3D film
        return '' if values['intensity'] is not None else 'needs intensity, an expression of x, y and z'
    kind = values['shape']
    if (values['center_x'] is None) != (values['center_y'] is None):
        return 'give both center_x and center_y, or none of them'
    if kind == EXPRESSION:
        return '' if values['intensity'] is not None else 'shape expression needs intensity, an expression of x and y'
    if kind == RING:
        if values['ring_radius'] is None or values['ring_width'] is None:
            return 'shape ring needs ring_radius and ring_width'
        if values['ring_radius'] == 0.0 and values['wave_number']:
            return 'a spot (ring_radius 0) has no waves around it: set wave_number to 0'
        if values['contrast'] and not values['wave_number']:
            return 'contrast needs wave_number >= 1: with 0 there are no crests around the ring'
        return ''
    rows = values['profile'] or ()
    if len(rows) < 2:
        return 'shape table needs profile, at least two rows of radius and value'
    radii = [row[0] for row in rows]
    if radii[0] < 0.0 or any(after <= before for before, after in zip(radii, radii[1:])):
        return 'the radii of profile must be >= 0 and rise from row to row'
    return '' if min(row[1] for row in rows) >= 0.0 else 'the values of profile must be >= 0: they stand for |E|^2'


def _apply_pattern(ctx, solver, feature_spec, values, selection):
    from .light_pattern import ring_pattern, table_pattern
    problem, amount = _amount(values)
    problem = problem or _shape_problem(values)
    if problem:
        raise ValueError(f"{PATTERN_FEATURE} '{feature_spec.name}': {problem}")
    if values.get('shape', EXPRESSION) == EXPRESSION:
        return _light(solver, feature_spec, values, amount, lambda points, middle: at_points(ctx, values['intensity'], points))
    centre = None if values['center_x'] is None else (float(values['center_x']), float(values['center_y']))
    if values['shape'] == RING:
        pattern = ring_pattern(float(values['ring_radius']), float(values['ring_width']), int(values['bright_rings']),
                               int(values['wave_number']), float(values['contrast']), math.radians(values['phase']),
                               centre)
    else:
        pattern = table_pattern(*zip(*values['profile']), centre)
    return _light(solver, feature_spec, values, amount, pattern)


def _light(solver, feature_spec, values, amount, pattern):
    from .definition_optomechanics import library_permittivity
    from .light_pattern import LightPattern
    permittivity = values['helium_permittivity']
    return LightPattern(solver, feature_spec.name, pattern, amount,
                        permittivity=library_permittivity() if permittivity is None else permittivity,
                        wavelength=values['wavelength'], frequency_pull=values['frequency_pull'],
                        normal_fraction=values['normal_fraction'], quality=values['optical_quality'])


def _pattern_result(session, solver, light, feature_spec, options):
    from .light_pattern import COLUMNS
    _require_solved(solver, feature_spec)
    messages = light.heat_messages()
    return _table(COLUMNS, [light.row()], notes=[text for level, text in messages if level == 'info'],
                  warnings=[text for level, text in messages if level == 'warning'])


def _apply_traps(ctx, solver, feature_spec, values, selection):
    from .vortex_traps import VortexTraps
    return _traps(VortexTraps, solver, feature_spec, values)


def _apply_surface_traps(ctx, solver, feature_spec, values, selection):
    from .vortex_traps_surface import SurfaceTraps
    return _traps(SurfaceTraps, solver, feature_spec, values)


def _traps(kind, solver, feature_spec, values):
    return kind(solver, feature_spec.name, core_radius=values['core_radius'], friction=values['friction'],
                transverse_friction=values['transverse_friction'], largest_number=values['largest_number'])


def _traps_result(session, solver, traps, feature_spec, options):
    from .vortex_traps import COLUMNS
    _require_solved(solver, feature_spec)
    rows, notes, warnings = traps.table()
    friction, transverse = traps.friction()
    if solver.static_space.kind != 'surface':
        names = [name for name, _ in COLUMNS]
        x, y = names.index('x'), names.index('y')
        notes = notes + rim_notes(solver, traps.edges(), [(row[x], row[y]) for row in rows])
    return _table((*COLUMNS, *traps.extra_columns), rows, notes=notes, warnings=warnings, friction=friction,
                  transverse_friction=transverse)


def _require_solved(solver, feature_spec) -> None:
    if solver._profile is None:
        raise ResultNotSolved(f"{feature_spec.type} '{feature_spec.name}': needs a solve first")


def _validate_pattern(vctx, physics_spec, feature_spec, values):
    problems = [text for text in (_amount(values)[0], _shape_problem(values)) if text]
    return [Issue('error', feature_path(physics_spec, feature_spec), text) for text in problems]


def validate(vctx, physics_spec, values) -> list:
    """One trap_table per film; steady light beside the laser of a run in time."""
    if physics_spec.type not in (FILM_TYPE_NAME, SURFACE_TYPE_NAME):
        return []
    traps = enabled(physics_spec, TRAP_FEATURE)
    if physics_spec.type == SURFACE_TYPE_NAME and mirror_faces(vctx.spec):
        return [Issue('error', feature_path(physics_spec, feature),
                      f"the model is cut by a mirror plane ({', '.join(mirror_faces(vctx.spec))}): the flow of one vortex is "
                      'not even about it. Draw the whole object') for feature in traps]
    liquid = enabled(physics_spec, 'filled_volume', 'corner_helium') if physics_spec.type == SURFACE_TYPE_NAME else ()
    if liquid and traps:
        return [Issue('error', feature_path(physics_spec, feature),
                      f"the flow around a vortex leaves out the helium of '{liquid[0].name}' ({liquid[0].type}): remove or "
                      'disable one of the two') for feature in traps]
    if traps and physics_spec.type == SURFACE_TYPE_NAME and element_order(values) != 2:
        return [Issue('error', feature_path(physics_spec, feature),
                      "traps on a 3D solid need the setting discretization 'quadratic'") for feature in traps]
    lasers = enabled(physics_spec, LIGHT_DRIVE_FEATURE) if vctx.study_type == TIME_DEPENDENT_STUDY else ()
    beside = [Issue('info', feature_path(physics_spec, feature),
                    f"pulls on the film all through this run with the strength typed here, and the light of "
                    f"'{lasers[0].name}' ({LIGHT_DRIVE_FEATURE}) pulls on it as well: right for two lights. If both "
                    'are the same light, disable this feature. The heat of this light is not in the run, only that of '
                    'the laser')
              for feature in enabled(physics_spec, PATTERN_FEATURE)] if lasers else []
    solved = enabled(physics_spec, 'optical_deformation') if vctx.study_type in OPTOMECHANICAL_STUDIES else ()
    if solved:
        beside += [Issue('info', feature_path(physics_spec, feature),
                         f"pulls on the film, and the solved light of '{solved[0].name}' (optical_deformation) pulls "
                         'on it as well: right for two lights. If both are the same light, disable one of the two')
                   for feature in enabled(physics_spec, PATTERN_FEATURE)]
    return beside + [Issue('error', feature_path(physics_spec, feature),
                  f'a film has one {TRAP_FEATURE}: remove or disable the others')
            for feature in traps[1:]]


HEAT_HELP = ('On a film that heat warms (heat_superfluid_temperature, steady_photons of light_heating) W has the '
             'thickness and the superfluid fraction at the temperature of each place, and two columns follow: '
             'depth_by_pull and depth_by_heat [J], the depth less that between the same two places on the film without '
             'the pull of the light, or without the heat; below 0 it works against the trap. Heat makes a connected '
             'film thicker where it is warm, as the pull does where it is bright: both drive vortices out of the '
             'light. A note gives the changes of thickness and superfluid fraction and the superflow that feeds the '
             'evaporation against the escape_speed: it is not in W')
_RING = (('shape', (RING,)),)
_ROUND = (('shape', (RING, TABLE)),)
_NEEDS_PULL = 'Needs frequency_pull. '
FLAT_FEATURES = (
    FeatureType(
        PATTERN_FEATURE, 'Light on the film', 'domain_condition', None, result_kind='table',
        params=(
            Param('shape', 'choice', EXPRESSION, label='Shape', choices=(EXPRESSION, RING, TABLE),
                  choice_labels=((EXPRESSION, 'Formula in x and y'), (RING, 'Ring or round spot'),
                                 (TABLE, 'Table against the radius')),
                  help='How the pattern g(x, y) of |E|^2 on the film is given. Its largest value on the film counts '
                       'as 1; the strength comes from peak_field_squared, photon_number or stored_energy.',
                  tip='How you describe where the light is bright.'),
            Param('intensity', 'float', None, label='Brightness', unit='1', optional=True, field_dependent=True,
                  visible_if=(('shape', (EXPRESSION,)),),
                  help='Relative |E|^2 as an expression of x, y [m] and the parameters, >= 0 on the film; only its '
                       'shape counts.',
                  tip='A formula in x and y. Only the shape matters: the strength is set below.\n\nExample: 1 + '
                      'cos(k*x).'),
            Param('center_x', 'float', None, label='Centre x', unit='m', optional=True, visible_if=_ROUND,
                  help='Centre of a ring or table. Empty: the centre of the film area.',
                  tip='Empty: the middle of the film.'),
            Param('center_y', 'float', None, label='Centre y', unit='m', optional=True, visible_if=_ROUND,
                  help='Centre of a ring or table. Empty: the centre of the film area.',
                  tip='Empty: the middle of the film.'),
            Param('ring_radius', 'float', None, label='Ring radius', unit='m', min=0.0, optional=True, visible_if=_RING,
                  help='r0 of g ~ H_(p-1)(x)^2 exp(-x^2) (1 + C cos(2 M phi + phase)), x = (r - r0) / ring_width. 0: '
                       'a round spot.',
                  tip='Distance of the bright ring from its centre. 0 makes a round spot.'),
            Param('ring_width', 'float', None, label='Ring half width', unit='m',
                  min=0.0, min_exclusive=True, optional=True,
                  visible_if=_RING,
                  help='Half width of |E|^2 where it has fallen to 1 / e (bright_rings 1).',
                  tip='Half the width of the bright ring, measured where the light has fallen to about a third.'),
            Param('bright_rings', 'int', 1, label='Bright rings', min=1, max=12, visible_if=_RING,
                  help='p: radial order of the light, p bright rings side by side with p - 1 dark ones between.',
                  tip='How many bright rings lie side by side.'),
            Param('wave_number', 'int', 0, label='Waves around the ring', min=0, max=100000, visible_if=_RING,
                  help='M: wavelengths of the light around the ring. A standing pattern has 2 M bright spots.',
                  tip='How many wavelengths of the light fit around the ring. Standing light has twice as many '
                      'bright spots.'),
            Param('contrast', 'float', 0.0, label='Standing-wave contrast', min=0.0, max=1.0, visible_if=_RING,
                  help='C: 0 light that runs one way (even around the ring), 1 light sent both ways with equal '
                       'strength (dark spots without light). The part of the field along the ring lowers it. The '
                       'mean brightness is kept.',
                  tip='0: light runs one way round, no spots. 1: equal light both ways, fully dark spots in between.'),
            Param('phase', 'float', 0.0, label='Phase', unit='deg', visible_if=_RING,
                  help='Turns the spots: by -phase / (2 M).', tip='Shifts the spots around the ring.'),
            Param('profile', 'table', None, label='Brightness against radius', optional=True,
                  columns=(('r', 'm'), ('value', '1')), visible_if=(('shape', (TABLE,)),),
                  help='Relative |E|^2 (or pull per photon and area) of the upper face against r, e.g. read from an '
                       'axisymmetric model; linear between the rows, 0 beyond the last radius.',
                  tip='Radius and brightness, one row each. Only the shape matters.'),
            Param('peak_field_squared', 'float', None, label='Peak |E|^2', unit='V^2/m^2', min=0.0, min_exclusive=True,
                  optional=True,
                  help='Largest |E|^2 on the film (peak phasor, vacuum side of the surface). Give exactly one of '
                       'peak_field_squared, photon_number and stored_energy.',
                  tip='Strength of the light at its brightest place on the film.'),
            Param('photon_number', 'float', None, label='Number of photons', unit='1', min=0.0, min_exclusive=True,
                  optional=True, help=_NEEDS_PULL + 'Photons N in the resonator whose light this is.',
                  tip='Photons stored in the resonator.'),
            Param('stored_energy', 'float', None, label='Stored energy', unit='J',
                  min=0.0, min_exclusive=True, optional=True,
                  help=_NEEDS_PULL + 'Energy N h c / wavelength in the resonator. The power it loses is 2 pi f x '
                                     'this / Q.',
                  tip='Light energy in the resonator.'),
            Param('wavelength', 'float', 1.55e-6, label='Wavelength in vacuum', unit='m', min=0.0, min_exclusive=True,
                  help='Of the light, to change photons into energy.', tip='Colour of the light.'),
            Param('frequency_pull', 'float', None, label='Frequency pull', unit='Hz/m',
                  min=0.0, min_exclusive=True, optional=True,
                  help='How far the optical frequency falls per metre of film added evenly on the drawn film: '
                       '|uniform_g_om| / (2 pi) of an optomechanical_coupling table, less the share of faces that '
                       'are not drawn (rim, underside). About f (eps - 1) / (2 L) for light of the depth L in the '
                       'solid; some 1e18 for a disk about a micrometre thick or less.',
                  tip='Shift of the light\'s frequency per metre of film thickness: 1e18 means 1 GHz per nanometre.'),
            Param('normal_fraction', 'float', 0.0, label='Share of the field across the surface', min=0.0, max=1.0,
                  help='q = |E_n|^2 / |E|^2 at the surface (vacuum side), the same everywhere; that part pushes 1 / '
                       'eps as much. 0: light polarised along the surface. Only relates peak_field_squared to the '
                       'push.',
                  tip='0: the field lies in the surface. 1: it stands on it. Matters by a few percent only.'),
            Param('helium_permittivity', 'float', None, label='Permittivity of helium',
                  min=1.0, min_exclusive=True, optional=True,
                  help='Relative permittivity of the liquid. Empty: that of the library material helium_4.',
                  tip='Empty: the library value of liquid helium.'),
            Param('optical_quality', 'float', None, label='Quality factor of the light', unit='1',
                  min=0.0, min_exclusive=True, optional=True,
                  help='Loaded Q of the resonance, only for power_lost = 2 pi f x stored energy / Q. Needs '
                       'frequency_pull.',
                  tip='How long the resonator keeps its light. Only tells how much power it loses.')),
        summary='Steady light on the film, drawn as a pattern of bright and dark. The film gets thicker where it is '
                'bright, and vortices are drawn to the dark, thin places. The heat of the light needs a heat physics.',
        description='Adds V = -(eps0 / (4 rho)) (eps_h - 1) (|E_t|^2 + |E_n|^2 / eps_h) to the static film equation in '
                    'every study; several light_pattern features add up. The light does not change in time. Result, '
                    'one row: photons, stored energy, peak |E|^2, peak pressure on the surface, largest increase and '
                    'decrease of the thickness by this light, optical_shift of the resonance by that change, area int '
                    'g dA, power lost (needs optical_quality). NOT INCLUDED, AND USUALLY FAR LARGER: HEAT. Light that '
                    'is absorbed warms the film and pulls helium to the warm place. A glass microsphere warms by 0.24 '
                    'mK per absorbed pW at 0.28 K (4.1e-9 W/K, arXiv:2208.05660), so a few nW are about 1 K: a trap as '
                    'computed here survives only if a very small part of the lost light is absorbed. Compare '
                    'power_lost with 4e-9 W/K times the warming you can bear. A heat physics with your absorbed power '
                    'and the coupling heat_superfluid_temperature adds this to the same thickness, which the '
                    'trap_table reads and shares out between pull and heat; so does light_heating with steady_photons '
                    'for typed light. Without them a run leaves it out, and a note says from which absorption on it '
                    'outweighs the pull. Also '
                    'not included: the light solved again on '
                    'the changed film, its fall over the film thickness (a few %).',
        apply=_apply_pattern, result=_pattern_result, validate=_validate_pattern, grids=_GRIDS),
    FeatureType(
        TRAP_FEATURE, 'Vortex traps', 'monitor', None, result_kind='table',
        params=(
            Param('friction', 'float', None, label='Mutual friction', unit='1', min=0.0, optional=True,
                  help='alpha of vortex_motion, for settling_time, loss_over_kt, time_held and held_at_least. Empty: '
                       'that of the vortex_motion feature; without one these columns stay empty. No value is built '
                       'in: 2e-6 fits vortices on smooth silica at 0.5 K (7.5 nm, arXiv:1902.04409), older films '
                       'gave 1e-2 to 1 (review: arXiv:2011.12968). With little friction time_held goes as 1 / alpha.',
                  tip='Drag of the resting normal liquid on a vortex. It decides how long heat takes to shake a '
                      'vortex out.\n\nEmpty: as in the motion of the vortices. Measured values run from 0.000002 to '
                      '1.'),
            Param('transverse_friction', 'float', None, label='Transverse friction', unit='1',
                  min=-1.0, max=1.0, optional=True,
                  help='alpha_t of vortex_motion. Empty: as there, else 0.', tip='Usually 0 or empty.'),
            Param('core_radius', 'float', CORE_RADIUS, label='Vortex core radius', unit='m',
                  min=0.0, min_exclusive=True, max=1e-7,
                  help='Radius a0 at which the energy of the flow stops: as in the vortex_table.',
                  tip='Size of the hole in the middle of a vortex, about an atom wide.'),
            Param('largest_number', 'int', 40, label='Traps listed', min=1, max=1000,
                  help='The deepest ones are kept, a ring counts as one; a note says when more were found. Each '
                       'costs some 70 flow solves, a ring some 200.',
                  tip='How many traps to list, deepest first.')),
        summary='Finds the places where the film holds a vortex, for example just inside a bright ring of light: how '
                'deep each trap is, and how long heat leaves a vortex in it.',
        description='Energy W(x) of one quantum on the film at rest (its whole thickness profile: light, substrate, '
                    'fountain pressure of a coupled heat physics, currents around holes; without the other vortices, '
                    'which push far harder than most light at distances of a few um, and without pin_site). The outer edge is '
                    'a wall: a film that goes on around the rim pulls less, its traps are deeper (vortex_table). One row '
                    'per minimum, deepest first: place, thickness and temperature there (of the solid below with a '
                    'coupled heat physics, else that of the film), depth = W at the lowest pass that leads to a trap '
                    'as deep or to an edge - W at the minimum, over k_B T, way_out (what lies behind) and place of '
                    'that pass. Hollows below about 1 k_B T count as part of a deeper trap. orbit_frequency of small '
                    'circles, against the sense of the vortex (empty for a ring), the limit that the turns of a '
                    'vortex_motion near as they shrink: wide ones are slower. A note names traps too narrow for the '
                    'mesh to give it to 3 %; escape_speed: superflow past the '
                    'place that carries the vortex over the pass when it rises slowly (a sudden one with little friction needs less, about '
                    '0.7 of it); settling_time of the orbits, for a ring onto its bottom; time_held: mean time until heat '
                    'lifts the vortex out of the trap, a ring trap as a whole wherever it was on it, '
                    'over all passes about as low; held_at_least: the same if friction did refill the hottest orbits '
                    'at once, a lower bound that hardly depends on a small friction; loss_over_kt: friction loss of '
                    'one orbit at the height of the pass over k_B T (below 1 time_held goes as 1 / friction); escape: '
                    'saddle, ring (passes alike all around), slow_loss (low walls between the passes, little friction), or why no '
                    'time is given: too_shallow (depth < 3 k_B T), no_friction, no_friction_given, no_temperature, '
                    'neither_saddle_nor_ring, no_pass (the energy falls to all sides), loss_unknown, '
                    "practically_for_ever; shape: 'point', or 'ring' for a closed valley, as inside an even ring of light, "
                    'then x, y is its lowest place, ring_radius its length / (2 pi), and depth what it takes to leave the '
                    'ring, not to move along it (a note tells how much the energy changes along the bottom). Minima on the '
                    'bottom of a ring that hold more than 1 k_B T and 1 % of that depth have rows of their own, with the '
                    'depth to the next one. In derived values orbit_frequency > 0 marks the point traps, ring_radius > '
                    "0 the rings: 'depth*(orbit_frequency > 0)' with operation max is the deepest point trap. "
                    'sense either: both senses alike (no currents around holes). The field '
                    'vortex_energy (0 without a trap_table) shows W of a counter-clockwise quantum. That light traps a '
                    'vortex this way follows from published parts (energy of a vortex on uneven film, arXiv:0807.0413; '
                    'push of light on a film), no measurement is known. The times are orders of magnitude: an error of '
                    '1 k_B T in the depth is a factor of 3, and the temperature counts as much. Traps alike by '
                    'symmetry show the error of the mesh: with 2 to 3 element edges from minimum to pass about 1 % in '
                    'depth, 5 % in orbit_frequency and time_held, 30 % in held_at_least, which counts passes whose '
                    f'heights differ by that error. {HEAT_HELP}.',
        apply=_apply_traps, result=_traps_result, grids=_GRIDS),
)
_FLAT = {entry.name: entry for entry in FLAT_FEATURES}


def _in_3d(text, *changes) -> str:
    """A text of the flat film with what is different in 3D; every change has to find its place."""
    for old, new in changes:
        if text.count(old) != 1:
            raise AssertionError(f'the text of the flat film changed: {old!r}')
        text = text.replace(old, new)
    return text


SURFACE_FEATURES = (
    replace(
        _FLAT[PATTERN_FEATURE], grids=_GRIDS_3D,
        params=tuple(replace(param, optional=True, visible_if=(),
                             help='Relative |E|^2 on the film as an expression of x, y, z [m] and the parameters, >= 0; only its '
                                  'shape counts. A spot of the radius w (1 / e) around (x0, y0, z0): '
                                  'exp(-((x - x0)**2 + (y - y0)**2 + (z - z0)**2) / w**2). It falls on every coated face that '
                                  'the expression reaches: no face shades another one.',
                             tip='A formula in x, y and z. Only the shape matters: the strength is set below.')
                     if param.name == 'intensity' else param
                     for param in _FLAT[PATTERN_FEATURE].params
                     if param.name not in ('shape', 'center_x', 'center_y', 'ring_radius', 'ring_width', 'bright_rings',
                                           'wave_number', 'contrast', 'phase', 'profile')),
        description=_in_3d(_FLAT[PATTERN_FEATURE].description, (
            'so does light_heating with steady_photons for typed light. ', ''), (
            'trap_table reads and shares out between pull and heat; ',
            'trap_table reads and shares out between pull and heat. Light that is solved, not typed: '
            'optical_deformation in an optomechanics study, its heat by light_heating with steady_photons. '))),
    replace(
        _FLAT[TRAP_FEATURE], grids=_GRIDS_3D, apply=_apply_surface_traps,
        summary='Finds the places where the film on the solid holds a vortex, for example a dark spot between bright ones: how '
                'deep each trap is, and how long heat leaves a vortex in it.',
        description=_in_3d(_FLAT[TRAP_FEATURE].description, (
            'without the other vortices, which push far harder than most light at distances of a few um, and without pin_site). '
            'The outer edge is a wall: a film that goes on around the rim pulls less, its traps are deeper (vortex_table). ',
            'without the other vortices, which push far harder than most light at distances of a few um, and without pin_site), '
            'the flow over all faces and around the rims included. Solved light counts as light_pattern does '
            '(optical_deformation in an optomechanics study). The film must end somewhere (uncoated_solid), and not go '
            'through a hole of the solid. Within 2 mesh elements of a sharp edge, where the film gets thin, the energy is off by '
            'up to half of kappa^2 rho_s h / (4 pi) (a warning gives it in J), from there on right to 2 to 3 % of what it falls '
            'by towards the edge. The search solves the flow for a vortex at every corner of the film mesh: some 25 to 60 s for 3000 '
            'film elements, 2 minutes for 8000. '), (
            '. In derived values', '. Columns z and pass_z follow behind ring_radius. A sharp edge of the solid holds vortices '
            'by itself: that is no row, but a way_out (sharp_edge). In derived values'))),
)
