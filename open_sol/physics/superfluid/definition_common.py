"""What the definitions of all superfluid film types share: type names, settings, the helium and filling objects made of
them, the features of the film itself (coating, held edges, loads, damping, probes, tables) and their validation."""
# A topic adds a module definition_<topic>.py with FEATURES (a FeatureType tuple for every film type), registers with the
# solver in its apply callbacks (solver header: registration points) and is listed in definition_topics.TOPICS.
import math
from types import SimpleNamespace

import numpy as np

from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.harmonic_probe import HarmonicProbeRecord, harmonic_probe_result
from ...core.solver_base import ResultNotSolved
from ...model.definition_helpers import (eigen_role, element_order, enabled_feature_entities, optional_material_param,
                                         plain_number, selected_material_data, study_frequencies, superlu_sized,
                                         validate_points_inside)
from ...model.expressions import Expression, ExpressionError, compile_expression, evaluate_scalar
from ...model.geometry import expand_entities
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, OPTOMECHANICAL_STUDIES,
                             TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path, resolve_values)
from ...solvers.direct_estimates import SPLU_LIMIT_UNKNOWNS, SPLU_WARN_UNKNOWNS
from ...solvers.host_direct import HOST_DIRECT_DOUBLE_BACK_ENDS, host_library_remedy
from ...solvers.roles import SolverRole
from ...solvers.sparse_direct import scipy_available
from . import helium_data
from .crests import resonance_crests
from .helium_cell import AREA_SOURCES, CELL_AREA, MEASURED_POINT, HeliumDose, dose_state, gas_deficit
from .laws import STANDARD_GRAVITY, VanDerWaals, dispersion_wavenumber, pressure_deficit, reservoir_deficit
from .solver import (ALPHA_ARRAY, FEW_ELEMENTS, FILLINGS, GAS_PRESSURE, HELIUM_DOSE, LOST_ELEMENTS, MEAN_THICKNESS,
                     NEAREST_ONLY, PRESSURE_RATIO, RESERVOIR_HEIGHT, VOLUME, Filling, HeliumState)

FILM_TYPE_NAME, AXISYMMETRIC_TYPE_NAME = 'superfluid_film', 'superfluid_film_axisymmetric'
SURFACE_TYPE_NAME = 'superfluid_film_3d'
FILM_GRIDS = (TENSOR_MESH, TRIANGLE_MESH)       # tensor: 1D models only (validation refuses a 2D one)
FILM_FEATURE, HELD_EDGE_FEATURE, DAMPING_FEATURE = 'film', 'held_edge', 'linear_damping'
UNCOATED_FEATURE = 'uncoated_solid'
COUPLING_FEATURE = 'optomechanical_coupling'    # definition_optomechanics; the optomechanical studies solve films with one
FILM_TEMPERATURE_FEATURE, HEAT_DRIVE_FEATURE, EVAPORATION_FEATURE = 'film_temperature', 'heat_drive', 'evaporation'
# features with which the waves decay or relax: modes need target_frequency > 0, their matrices are complex or unsymmetric
DAMPING_FEATURES = (DAMPING_FEATURE, FILM_TEMPERATURE_FEATURE)
# features that drive the film in a frequency response study
LIGHT_DRIVE_FEATURE = 'light_drive'
DRIVE_FEATURES = ('pressure_drive', HEAT_DRIVE_FEATURE, LIGHT_DRIVE_FEATURE)
TENSOR_FEATURE = 'response_tensor'
FILM_SEARCHES = ('nearest', 'band')           # PhysicsType.eigen_searches (solver.solve_eigenfrequencies_band)
NEAREST_FEATURES = ('vortex_splitting', 'vortex_count', 'swing')      # = definition_vortices.SPLITTING_FEATURES (it
                                              # imports this module): no band search with them
MOTION_COUPLING = 'solid_superfluid_motion'           # = coupling.definitions_superfluid_motion's (not imported)
_SOLID_OF = {AXISYMMETRIC_TYPE_NAME: 'solid_mechanics', SURFACE_TYPE_NAME: 'solid_mechanics_3d'}     # that it joins
BY_TEMPERATURE, TYPED = 'by_temperature', 'typed'
EIGEN_STUDIES = (EIGENFREQUENCY_STUDY, *OPTOMECHANICAL_STUDIES)   # studies that solve film modes with the 'eigen' solver
DEFAULT_THICKNESS = 10e-9
NEAR_TRANSITION = 0.1                           # [K] below the bulk transition where a warning follows
_SOLID_PROPERTIES = (ALPHA_ARRAY, 'youngs_modulus', 'c11')   # a material with one of these is a solid
EMPTY_MATERIALS = ('vacuum', 'air', 'helium_4')      # library or typed materials a film may face

# ---- material ----
MATERIAL_PROPERTIES = (
    optional_material_param(
        ALPHA_ARRAY, 'Van der Waals coefficient', 'm^5/s^2', (ALPHA_ARRAY,), 0.0,
        'Attraction of a helium-4 film to this solid: chemical potential per mass -alpha_vdw / h^3 at film thickness h '
        '(so alpha_vdw = g x height x h^3 of a film above a bath). In the library: silica 2.6e-24, silicon 3.5e-24, '
        'calcium fluoride 2.2e-24.',
        'How strongly this solid pulls a helium film onto its surface.\n\nTypical: 2.6e-24 for glass.'),
)

# ---- settings ----
_GIVEN = {kind: (('filling', (kind,)),) for kind in FILLINGS}
_TYPED = (('helium_properties', (TYPED,)),)

HELIUM_SETTINGS = (
    Param('helium_properties', 'choice', BY_TEMPERATURE, label='Helium properties', choices=(BY_TEMPERATURE, TYPED),
          choice_labels=((BY_TEMPERATURE, 'From the temperature'), (TYPED, 'Typed values')),
          help='by_temperature: density, surface tension and superfluid fraction of bulk helium-4 at saturated vapour '
               'pressure from the tables of physics.superfluid.helium_data. A film of a few atomic layers has a smaller '
               'superfluid fraction than the bulk, which these tables do not hold: type a measured value then.',
          tip='Where the properties of the liquid come from: tables for bulk helium-4, or your own numbers.'),
    Param('temperature', 'float', 0.5, label='Temperature', unit='K', min=0.0, max=helium_data.T_MAX,
          help='Of the film and its vapour. Sets the helium properties and, with a pressure ratio, the thickness. Below '
               'about 0.7 K the film is almost all superfluid; near 2.17 K nothing flows without friction any more.',
          tip='Temperature of the film. Superfluid helium exists below 2.17 K.'),
    Param('helium_density', 'float', 145.1, label='Helium density', unit='kg/m^3', min=0.0, min_exclusive=True,
          visible_if=_TYPED, help='Total density of the liquid (145.1 at low temperature).',
          tip='Mass per volume of the liquid.'),
    Param('helium_surface_tension', 'float', 3.54e-4, label='Helium surface tension', unit='N/m', min=0.0,
          visible_if=_TYPED, help='Against the vapour (3.54e-4 at low temperature).',
          tip='Pull of the liquid surface that keeps it flat.'),
    Param('superfluid_fraction', 'float', 1.0, label='Superfluid fraction', unit='1', min=0.0, min_exclusive=True,
          max=1.0, visible_if=_TYPED,
          help='Superfluid density / density, the same over the whole film. The normal rest sticks to the wall.',
          tip='Share of the liquid that flows without friction. 1 well below 0.7 K.'),
    Param('surface_tension', 'bool', True, label='Surface tension',
          help='Adds the surface energy sigma |grad h|^2 / 2: ripples shorter than 2 pi x the healing length '
               'sqrt(sigma / (rho f)) (about 0.35 um at 10 nm on glass) are faster than third sound, and thickness steps are '
               'smoothed over the healing length. Off: pure third sound, thickness follows the substrate point by point.',
          tip='Includes the pull of the liquid surface. It matters for ripples below about a micrometre.'),
    Param('retardation_length', 'float', None, label='Retardation length', unit='m', min=0.0, min_exclusive=True,
          optional=True,
          help='Attraction alpha / (h^3 (1 + h / length)): finite light speed weakens it as the film grows. Empty: '
               'the plain 1 / h^3 law, exact for a few nm only. With a length of 23 nm third sound is 7 % slower at '
               '5 nm, 12 % at 10 nm, 28 % at 30 nm. Published pairs of alpha and length (use both numbers or neither): '
               'silicon 4.05e-24 m^5/s^2 and 23 nm (arXiv:cond-mat/0605663), copper 5.40e-24 and 19.3 nm '
               '(arXiv:1309.0770). None was found for silica or calcium fluoride.',
          tip='The thickness at which the attraction of the solid has dropped to half of the simple law. It matters '
              'above a few nanometres: about 12 % in the wave speed at 10 nm.\n\n'
              'Typical: 20 nm. Empty: no weakening.'),
)

FILLING_SETTINGS = (
    Param('filling', 'choice', MEAN_THICKNESS, label='Amount of helium', choices=FILLINGS,
          choice_labels=((MEAN_THICKNESS, 'Mean film thickness'), (RESERVOIR_HEIGHT, 'Height above a bath'),
                         (PRESSURE_RATIO, 'Gas pressure / saturated pressure'), (VOLUME, 'Total volume'),
                         (GAS_PRESSURE, 'Gas pressure'), (HELIUM_DOSE, 'Fills of gas (as in an experiment)')),
          help='mean_thickness: every connected film part keeps area x thickness. reservoir_height: the film is in '
               'equilibrium with a bath of liquid below it. pressure_ratio: with gas below its saturated pressure. '
               'volume: a sealed cell, its film parts exchange helium through the vapour until their chemical '
               'potentials agree. gas_pressure: as pressure_ratio, from the pressure in Pa. helium_dose: fills of gas '
               'from a loading volume at room temperature condense in a cold cell and spread over all its walls, the '
               'gas and, once the films are saturated, a pool at the bottom; the drawn film is a small part of it at '
               'the same chemical potential. The film is then thinner where a potential (height, pressure, a weaker '
               'attraction) pushes it away.',
          tip='What sets how thick the film is.\n\n'
              '- Mean film thickness: you know it, for example from a measurement.\n'
              '- Height above a bath: the film creeps up from liquid below.\n'
              '- Gas pressure / saturated pressure, gas pressure: a film adsorbed from gas below saturation.\n'
              '- Total volume: the amount of liquid in the drawn film.\n'
              '- Fills of gas: what is set in an experiment, the gas let into the cold cell.'),
    Param('mean_thickness', 'float', DEFAULT_THICKNESS, label='Mean film thickness', unit='m', min=0.0,
          min_exclusive=True, visible_if=_GIVEN[MEAN_THICKNESS],
          help='Volume / area of each connected film part, filled volumes, their free surfaces and the helium of '
               'corner_helium left out. The model holds from about 3 atomic layers (1 nm); above 10 nm set a '
               'retardation length.',
          tip='Average thickness of the film. 2 to 30 nm is typical.'),
    Param('reservoir_height', 'float', 0.05, label='Height above the bath', unit='m', min=0.0, min_exclusive=True,
          visible_if=_GIVEN[RESERVOIR_HEIGHT],
          help='Height of the origin of the drawing above the liquid level; along the up direction the drawing adds its '
               'own coordinate. A thin film has h = (alpha / (g height))^(1/3): 17 nm at 5 cm on glass.',
          tip='How far the film lies above the liquid level it creeps up from. Higher means thinner.'),
    Param('pressure_ratio', 'float', 0.9, label='Pressure / saturated pressure', unit='1', min=0.0, max=1.0,
          min_exclusive=True, visible_if=_GIVEN[PRESSURE_RATIO],
          help='p / p_sat of the helium gas around the film, below 1: chemical potential (k T / m) ln(p / p_sat), so '
               'the temperature must be > 0.',
          tip='Gas pressure relative to that over bulk liquid. Closer to 1 means a thicker film.'),
    Param('volume', 'float', 1e-18, label='Liquid volume', unit='m^3', min=0.0, min_exclusive=True,
          visible_if=_GIVEN[VOLUME],
          help='Of all drawn film together, filled volumes and the helium of corner_helium included (a 1D model: per '
               'metre across, m^2; an axisymmetric one: of the whole ring).',
          tip='Volume of liquid spread over the drawn film.'),
    Param('gas_pressure', 'float', 1.8e-3, label='Gas pressure', unit='Pa', min=0.0, min_exclusive=True,
          visible_if=_GIVEN[GAS_PRESSURE],
          help='Absolute pressure of the helium gas at the film (1 mbar = 100 Pa), below the saturated vapour pressure '
               'p_sat of the temperature (2.1e-3 Pa at 0.5 K, 16 Pa at 1 K, 470 Pa at 1.5 K): chemical potential (k T '
               '/ m) ln(p / p_sat). A film of some nm lies a few per cent below p_sat, and 1 mK at 0.5 K changes p_sat '
               'by 3 %: pressure and temperature must be known that well. Below about 0.27 K no vapour is left (error: '
               'use helium_dose). A gauge at room temperature on a thin tube reads another pressure than the cold cell '
               '(thermomolecular effect).',
          tip='Pressure of the helium gas around the film, in the cold. 1 mbar is 100 Pa.\n\nVery cold helium has no '
              'measurable gas: give the fills instead.'),
    Param('fills', 'float', 20.0, label='Number of fills', unit='1', min=0.0, visible_if=_GIVEN[HELIUM_DOSE],
          help='Fills of the loading volume let into the cell since it was empty, together fills x fill_pressure x '
               'fill_volume / (R T) mol (ideal gas); parts of a fill count too. Sweep it for a filling curve. 0, or '
               'less than one atomic layer on the sample, is an error.',
          tip='How often the loading volume was emptied into the cold cell. More fills make a thicker film, until it '
              'is saturated and liquid collects at the bottom.'),
    Param('fill_pressure', 'float', 700.0, label='Pressure of a fill', unit='Pa', min=0.0, min_exclusive=True,
          visible_if=_GIVEN[HELIUM_DOSE],
          help='In the loading volume before it is opened to the cell (1 mbar = 100 Pa); all of it is taken to reach '
               'the cell, else give the drop of the pressure. Defaults of the dose: the setup of arXiv:2402.18259 and '
               '2508.19962, 7 mbar in 0.5 l per fill.',
          tip='Gas pressure in the loading volume before each fill. 1 mbar is 100 Pa.\n\nTypical: 700 Pa.'),
    Param('fill_volume', 'float', 0.5e-3, label='Loading volume', unit='m^3', min=0.0, min_exclusive=True,
          visible_if=_GIVEN[HELIUM_DOSE], help='At room temperature (1 l = 1e-3 m^3).',
          tip='Volume that holds the gas of one fill. 1 litre is 1e-3 m^3.'),
    Param('fill_temperature', 'float', 293.0, label='Temperature of the loading volume', unit='K', min=0.0,
          min_exclusive=True, visible_if=_GIVEN[HELIUM_DOSE], help='Of the gas when fill_pressure is read.',
          tip='Usually room temperature, 293 K.'),
    Param('cell_volume', 'float', 1e-3, label='Volume of the cell', unit='m^3', min=0.0, min_exclusive=True,
          visible_if=_GIVEN[HELIUM_DOSE],
          help='Inside of the cold cell (1 l = 1e-3 m^3). It sets the helium that stays gas, ideal at the pressure of '
               'the film: next to nothing below 0.5 K, 7.5e-6 kg per litre at 1 K and saturation, 13 fills of 7 mbar x '
               '0.5 l.',
          tip='Free volume of the cold cell. It matters above about 0.7 K, where part of the helium stays gas.'),
    Param('sample_height', 'float', 3e-3, label='Height above the bottom of the cell', unit='m', min=0.0,
          min_exclusive=True, visible_if=_GIVEN[HELIUM_DOSE],
          help='Of the origin of the drawing; along the up direction the drawing adds its own coordinate. It limits '
               'the film: above h = (alpha / (g height))^(1/3) (31 nm at 3 mm with alpha 0.9e-24) more helium only '
               'fills the pool.',
          tip='How far the sample lies above the bottom of the cell, where liquid collects. Higher means a thinner '
              'saturated film.'),
    Param('cell_height', 'float', None, label='Height of the cell', unit='m', min=0.0, min_exclusive=True,
          optional=True, visible_if=_GIVEN[HELIUM_DOSE],
          help='The walls are then spread evenly over 0 .. cell_height, with thinner films higher up, and the pool has '
               'the cross-section cell_volume / cell_height; one that reaches the sample is an error. Empty: every '
               'wall at the height of the sample and the level of the pool at the bottom, however much helium is '
               'given.',
          tip='Inner height of the cell.\n\nEmpty: all walls are taken at the height of the sample.'),
    Param('area_from', 'choice', MEASURED_POINT, label='Adsorbing area', choices=AREA_SOURCES,
          choice_labels=((MEASURED_POINT, 'From one measured thickness'), (CELL_AREA, 'Typed area')),
          visible_if=_GIVEN[HELIUM_DOSE],
          help='All surface in the cell that takes a film. measured_point: follows from the measured film thickness '
               'measured_thickness after measured_fills fills (scalar output adsorbing_area). cell_area: typed.',
          tip='How much surface the helium spreads over. One measured film thickness tells it better than the size of '
              'the cell.'),
    Param('measured_fills', 'float', 10.0, label='Fills of the measured point', unit='1', min=0.0, min_exclusive=True,
          visible_if=_GIVEN[HELIUM_DOSE],
          help='For area_from measured_point: fills, as those of `fills`, after which the film was measured_thickness '
               'thick.',
          tip='Number of fills after which the film thickness was measured. Not used with a typed area.'),
    Param('measured_thickness', 'float', 1.5e-9, label='Measured film thickness', unit='m', min=0.0, min_exclusive=True,
          visible_if=_GIVEN[HELIUM_DOSE],
          help='For area_from measured_point: on the sample after measured_fills fills, below the saturated film. A '
               'measured 0.15 nm per fill of 7 mbar (arXiv:2508.19962) is 1.5 nm after 10 fills.',
          tip='Film thickness on the sample at that point, for example from the shift of an optical resonance. Not '
              'used with a typed area.'),
    Param('measured_temperature', 'float', None, label='Temperature of the measured point', unit='K', min=0.0,
          max=helium_data.T_MAX, optional=True, visible_if=_GIVEN[HELIUM_DOSE],
          help='For area_from measured_point: at which it was measured. Empty: that of the film. Give it when '
               'temperature is swept, else the area is found anew at every temperature.',
          tip='Temperature during that measurement.\n\nEmpty: the temperature of the film.'),
    Param('cell_area', 'float', 26.4, label='Adsorbing area of the cell', unit='m^2', min=0.0, min_exclusive=True,
          visible_if=_GIVEN[HELIUM_DOSE],
          help='For area_from cell_area. It can be far larger than the plain walls (rough and porous parts, cold '
               'traps): 7 mbar x 0.5 l at 293 K are 4.0e-9 m^3 of liquid, at the measured 0.15 nm 26 m^2, against 0.05 '
               'm^2 of plain walls of a cell of 10 cm x 10 cm (if all the gas arrives).',
          tip='All surface in the cell that takes a film, often much more than the plain walls. Not used with a '
              'measured point.'),
    Param('cell_alpha', 'float', None, label='Van der Waals coefficient of the cell walls', unit='m^5/s^2', min=0.0,
          min_exclusive=True, optional=True, visible_if=_GIVEN[HELIUM_DOSE],
          help='Empty: that of the drawn film, which must then have a single one. With several on the drawn film a '
               'measured_thickness is that on a solid with cell_alpha. The retardation length is the same.',
          tip='How strongly the walls of the cell attract helium.\n\nEmpty: as the drawn solid.'),
    Param('gravity', 'float', STANDARD_GRAVITY, label='Gravity', unit='m/s^2', min=0.0,
          help='Pulls the film down along the up direction. Beside the van der Waals attraction of a thin film it only '
               'matters over heights of millimetres, and as what a bath height means.',
          tip='Acceleration of gravity; 0 switches it off.'),
)

TARGET_FREQUENCY = Param(
    'target_frequency', 'float', 0.0, label='Eigenfrequency target', unit='Hz', min=0.0,
    help='Studies that solve resonances (eigenfrequency, optomechanics, quantum_noise): those nearest it, also the '
         'wave an initial_mode feature starts from; 0 = the lowest ones (the constant potential of a closed film, which '
         'is no wave, never appears). '
         'With damping it must be > 0.',
    tip="Used only by studies that look for resonances: those closest to this frequency are found.\n\n"
        '0 finds the lowest ones; with damping give a value above 0.')
DISCRETIZATION = Param(
    'discretization', 'choice', 'quadratic', label='Discretization', choices=('quadratic', 'linear'),
    choice_labels=(('quadratic', 'Quadratic elements'), ('linear', 'Linear elements')),
    help='Lagrange order of the thickness and the velocity potential. Frequency errors fall as (k h)^4 for quadratic and '
         '(k h)^2 for linear elements. Where the potential or the substrate changes steeply within an element the '
         "static thickness can fail with 'did not converge': refine the mesh there or use linear elements, which do "
         'not overshoot.',
    tip='How the film varies inside each mesh element: quadratic is far more accurate per element, linear is more '
        'forgiving at sharp changes.')
AZIMUTHAL_ORDER = Param(
    'azimuthal_order', 'int', 0, label='Azimuthal order', min=0, max=10000,
    help='m of waves exp(-j m phi) around the axis; one order per run (sweep a parameter for several). The film at rest '
         'is always symmetric. For m >= 1 the energies, effective mass and zero-point thickness are those of the wave '
         'travelling around the axis; a standing wave cos(m phi) of the same height has half the mass.',
    tip='Number of wave crests around the axis.\n\n0: rings moving in and out.')

COMMON_SETTINGS = HELIUM_SETTINGS + FILLING_SETTINGS + (TARGET_FREQUENCY, DISCRETIZATION)

# 'linear': static thickness (every study) and driven film; its matrices are assembled on the host. 'eigen': the film
# pencil, symmetric but indefinite, so 'auto' stays with SuperLU's pivoting; cuDSS by choice
SOLVER_ROLES = {
    'linear': SolverRole('general', 'sparse_direct', precisions=('double',),
                         setting_choices={'back_end': ('auto', 'scipy_splu', 'cudss') + HOST_DIRECT_DOUBLE_BACK_ENDS},
                         flat_operator=True),   # a film on a surface, in a 3D model too
    'eigen': eigen_role(EIGEN_STUDIES, flat_operator=True)}

_SCALARS = {'film_area': 'coated area [m^2]', 'film_volume': 'liquid in the film [m^3]',
            'mean_thickness': 'volume / area [m]', 'min_thickness': 'smallest thickness [m]',
            'max_thickness': 'largest thickness [m]',
            'third_sound_speed': 'root mean square of the local speed of long waves [m/s]'}
_GAS_SCALARS = {'helium_chemical_potential': 'per mass, 0 for bulk helium (helium_dose: for the surface of a pool at '
                                             'the bottom of the cell) [m^2/s^2]',
                'gas_pressure': 'of the helium gas [Pa]'}
_DOSE_SCALARS = {**_GAS_SCALARS, 'helium_in_films': 'on all walls [kg]', 'helium_in_gas': '[kg]',
                 'helium_in_pool': 'liquid at the bottom of the cell, 0 below saturation [kg]',
                 'adsorbing_area': 'of all walls [m^2]',
                 'saturated_thickness': 'of a flat film at sample_height above a pool at the bottom [m]'}


def scalar_names(topics, values) -> tuple:
    """PhysicsType.scalar_outputs; topics: definition_topics.topic_scalars(), values: resolved settings."""
    given = {GAS_PRESSURE: _GAS_SCALARS, HELIUM_DOSE: _DOSE_SCALARS}.get(values['filling'], ())
    return (*_SCALARS, *topics, *given)


def _listed(scalars) -> str:
    return '; '.join(f'{name}: {text}' for name, text in scalars.items())


def scalars_help(topics) -> str:
    return ('Of the film at rest, all film parts together (a 1D model: per metre across): '
            f'{_listed({**_SCALARS, **topics})}. With the filling helium_dose, of the whole cell: '
            f'{_listed(_DOSE_SCALARS)} '
            f"(gas_pressure: only {' and '.join(_GAS_SCALARS)}).")


def helium_state(values) -> HeliumState:
    """HeliumState of resolved settings."""
    temperature = float(values['temperature'])
    if values['helium_properties'] == TYPED:
        fraction = float(values['superfluid_fraction'])
        density, tension = float(values['helium_density']), float(values['helium_surface_tension'])

        def superfluid_fraction(thickness, at=None):
            return np.full(np.shape(thickness), fraction)
    else:
        density = float(helium_data.density(temperature))
        tension = float(helium_data.surface_tension(temperature))

        def superfluid_fraction(thickness, at=None):
            return helium_data.superfluid_fraction(temperature if at is None else at, thickness)
    return HeliumState(temperature, density, tension if values['surface_tension'] else 0.0, superfluid_fraction)


def helium_dose(values) -> HeliumDose:
    """HeliumDose of resolved settings."""
    names = ('fill_pressure', 'fill_volume', 'fill_temperature', 'cell_volume', 'sample_height', 'area_from',
             'measured_fills', 'measured_thickness', 'cell_area', 'cell_height', 'cell_alpha', 'measured_temperature')
    measured, typed = values['measured_temperature'], values['helium_properties'] == TYPED
    return HeliumDose(**{name: values[name] for name in names},
                      measured_density=None if measured is None or typed else float(helium_data.density(measured)))


def filling(values) -> Filling:
    """Filling of resolved settings."""
    kind = values['filling']
    if kind == HELIUM_DOSE:
        return Filling(kind, float(values['fills']), helium_dose(values))
    return Filling(kind, float(values[kind]))


def solver_settings(ctx, physics_spec, values) -> dict:
    """Keyword arguments every film solver takes, from resolved settings and the model's solver nodes."""
    runtimes = ctx.solvers(physics_spec.name)
    return {'helium': helium_state(values), 'filling': filling(values),
            'gravity': values['gravity'], 'order': element_order(values),
            'retardation_length': values['retardation_length'], 'target_frequency': values['target_frequency'],
            'wave_study': ctx.study_type in EIGEN_STUDIES + (FREQUENCY_RESPONSE_STUDY, TIME_DEPENDENT_STUDY),
            'in_time': ctx.study_type == TIME_DEPENDENT_STUDY, 'free_scale': ctx.study_type in EIGEN_STUDIES,
            'linear_solver': runtimes.get('linear'), 'eigen_solver': runtimes.get('eigen')}


def is_solid(properties) -> bool:
    """A merged material with data only a solid has."""
    return any(properties.get(name) is not None for name in _SOLID_PROPERTIES)


def empty_regions(ctx) -> list:
    """(name, bool per element) of every material of the model that is vacuum or gas (EMPTY_MATERIALS)."""
    from ...materials import base_entry   # inside the function: the library imports physics.em
    libraries = {material.name: material.library for material in ctx.spec.materials}
    return [(region.name, region.mask) for region in ctx.material_regions
            if not is_solid(region.properties)
            and (base_entry(libraries.get(region.name)) or region.name.lower()) in EMPTY_MATERIALS]


def film_contacts(spec, shapes, parameters, physics_spec) -> dict:
    """{material name: contacts.touching_materials entries} of the materials that are neither a solid nor vacuum or
    gas and touch the film; {} where the drawing does not resolve."""
    from ...materials import base_entry
    from .contacts import touching_materials
    bare, empty = [], []
    for material, properties, _ in selected_material_data(spec):
        if not is_solid(properties):
            ((empty if (base_entry(material.library) or material.name.lower()) in EMPTY_MATERIALS
              else bare).append(material.name))
    if not bare:
        return {}
    contacts = {}
    try:
        uncoated = [name for feature in enabled(physics_spec, UNCOATED_FEATURE)
                    for name in expand_entities(spec, feature.selection)]
        for entry in touching_materials(spec, shapes, parameters, physics_spec, bare, empty, uncoated):
            contacts.setdefault(entry[0], []).append(entry)
    except (ValueError, KeyError, TypeError, ArithmeticError):    # a drawing that does not resolve: reported there
        return {}
    return contacts


def contact_issues(vctx, physics_spec) -> list:
    """Warnings for the film between touching objects, one per material."""
    from .contacts import contact_text
    return [Issue('warning', ('physics', physics_spec.name), contact_text(entries))
            for entries in film_contacts(vctx.spec, vctx.shapes, vctx.parameters, physics_spec).values()]


def substrate_masks(ctx, physics_spec) -> tuple:
    """(solids, empty, others) from the materials: bool per element where the material is a solid, bool per element where it
    is vacuum or gas (EMPTY_MATERIALS), and (name, bool per element) of each material that says neither, without
    those the validation of this build has warned about (contact_issues)."""
    shape = ctx.domain.materials.shape
    solids, empty, others = ctx.xp.zeros(shape, dtype=bool), ctx.xp.zeros(shape, dtype=bool), []
    vacant = empty_regions(ctx)
    for _, mask in vacant:
        empty |= mask
    names = {name for name, _ in vacant}
    for region in ctx.material_regions:
        if is_solid(region.properties):
            solids |= region.mask
        elif region.name not in names:
            others.append((region.name, region.mask))
    if others:
        told = film_contacts(ctx.spec, ctx.resolved_geometry, ctx.parameters, physics_spec)
        others = [entry for entry in others if entry[0] not in told]
    return solids, empty, others


# ---- feature callbacks ----
def at_points(ctx, value, points) -> np.ndarray:
    """A number or an expression of x, y (r, z; 3D: x, y, z) and the parameters at points (m, q, d)."""
    if not isinstance(value, (str, Expression)):
        return np.full(points.shape[:2], evaluate_scalar(value, ctx.parameters))
    names = {**ctx.parameters, 'x': points[..., 0],
             'y': points[..., 1] if points.shape[-1] > 1 else np.zeros(points.shape[:2])}
    if points.shape[-1] == 3:
        names['z'] = points[..., 2]
    return np.broadcast_to(np.asarray(compile_expression(value).evaluate(names), dtype=np.float64), points.shape[:2])


def typed_alpha(ctx, value, mask):
    """alpha_vdw of a film feature: None, a number, or one value per mesh element as an expression in a material gives."""
    if value is None:
        return None
    try:
        return ctx.eval_field(value, mask=mask, bounds_param=_ALPHA_PARAM)
    except ExpressionError as error:
        raise ExpressionError(f'alpha_vdw: {error}') from None


def _apply_film(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    solver.add_region(feature_spec.name, mask, typed_alpha(ctx, values['alpha_vdw'], mask))
    return None


def _apply_held_edge(ctx, solver, feature_spec, values, selection):
    if ctx.domain.grid_kind == TRIANGLE_MESH:
        solver.add_held(feature_spec.name, ctx.boundary_edges(selection.entities))
        return None
    if ctx.domain.grid_kind == TETRAHEDRON_MESH:
        solver.add_held(feature_spec.name, ctx.boundary_faces(selection.entities))
        return None
    if selection.objects:
        raise ValueError(f"held_edge '{feature_spec.name}': a 1D film is held at its ends x_lo / x_hi only")
    for face in selection.outer_faces:
        solver.add_held(feature_spec.name, face)
    return None


def _load_potential(ctx, values, mask):
    """f(solver, space) -> (m, q) potential [m^2/s^2] of a feature's pressure and potential params on masked elements."""
    def potential(solver, space):
        total = (at_points(ctx, values['pressure'], space.points) / solver.helium.density
                 + at_points(ctx, values['potential'], space.points))
        return total * solver.elements_in(mask)[:, None]
    return potential


def _apply_static_load(ctx, solver, feature_spec, values, selection):
    solver.add_static_potential(feature_spec.name,
                                _load_potential(ctx, values, ctx.domain_mask(selection.entities)))
    return None


def _apply_pressure_drive(ctx, solver, feature_spec, values, selection):
    potential = _load_potential(ctx, values, ctx.domain_mask(selection.entities))
    phasor = complex(math.cos(math.radians(values['phase'])), math.sin(math.radians(values['phase'])))
    kept = {}                                  # the load of the present linear film

    def drive(solver, film, omega):
        if kept.get('film') is not film:
            depth = potential(solver, film.space)
            loads = {'phi': phasor * film.potential_source(depth)}
            if film.wall is not None:
                from .driven_wall import wall_pressure
                pressure = film.density * film.space.at_quadrature(depth)
                loads['wall'] = phasor * wall_pressure(film.space, pressure)
            kept.update(film=film, loads=loads)
        return kept['loads']
    solver.add_drive(feature_spec.name, drive)
    return None


def _apply_linear_damping(ctx, solver, feature_spec, values, selection):
    rate = float(values['rate'])
    solver.add_linear_term(feature_spec.name,
                           lambda solver, film: film.add_flow_damping(rate))
    solver.damping_rates[feature_spec.name] = rate              # for the time stepper
    return None


class PointProbe:
    """Thickness change at one film point: a dof (triangles) or a sampling row (line); a record of the solver."""

    def __init__(self, name, row):
        self.row = row                         # f(solver) -> (dofs (n,), weights (n,))
        self.record = HarmonicProbeRecord('eta', unit='m', label=name)

    def value(self, solver, field):
        dofs, weights = self.row(solver)
        return np.dot(np.asarray(field)[dofs], weights)

    def reset(self) -> None:
        self.record.clear()

    def sample(self, solver, response) -> None:
        self.record.record(response.omega / (2.0 * math.pi), complex(self.value(solver, response.eta)))


def point_row(ctx, feature_spec, name):
    """PointProbe.row of a point object: the mesh node there, the interpolation inside a cell of a 1D model, or at the
    nearest place of the film faces of a 3D one."""
    where = f"the point '{name}' of {feature_spec.type} '{feature_spec.name}'"
    if ctx.domain.grid_kind == TRIANGLE_MESH:
        node = ctx.point_node(name)
        return lambda solver: (np.array([solver.dof_of_entity(node, where)]), np.ones(1))
    if ctx.domain.grid_kind == TETRAHEDRON_MESH:
        position, found = ctx.point_position(name), []

        def surface_row(solver):
            if not found:                      # the film faces are fixed once they exist
                found.append(solver.film_point(position, where))
            return found[0]
        return surface_row
    x = ctx.point(name)[0]

    def row(solver):
        edges = solver.edges
        cell = int(np.clip(np.searchsorted(edges, x, side='right') - 1, 0, len(edges) - 2))
        if not solver.region_mask[cell]:
            raise ValueError(f'{solver.label}: {where} does not lie on the film')
        reference = np.array([(x - edges[cell]) / (edges[cell + 1] - edges[cell])])
        matrix = solver.static_space.sampling_matrix([cell], reference)
        return matrix.indices, matrix.data
    return row


def _apply_film_probe(ctx, solver, feature_spec, values, selection):
    return solver.add_record(PointProbe(feature_spec.name, point_row(ctx, feature_spec, selection.objects[0])))


def _film_probe_result(session, solver, probe, feature_spec, options):
    return harmonic_probe_result(probe.record)


def _apply_resonance_table(ctx, solver, feature_spec, values, selection):
    return (PointProbe(feature_spec.name, point_row(ctx, feature_spec, selection.objects[0])) if selection.objects
            else None)


RESONANCE_COLUMNS = (('resonance_number', '1'), ('frequency', 'Hz'), ('frequency_imag', 'Hz'), ('q_factor', '1'),
                     ('effective_mass', 'kg'), ('zero_point_thickness', 'm'), ('wavelength', 'm'),
                     ('elements_per_wavelength', '1'), ('equipartition_error', '1'), ('residual', '1'))


# only on a vibrating solid: energy of the solid / total, its strongest mode (resonance_number there), the shift from it
# and its largest displacement / the motion the masses are for
SOLID_COLUMNS = (('solid_share', '1'), ('solid_mode', '1'), ('shift_from_solid', 'Hz'), ('solid_displacement', '1'))
CORNER_COLUMNS = (('corner_share', '1'),)   # only with corner_helium: energy of the helium in inner corners / total
# behind all others: crests.py, not in 1D; and with vortex_splitting or vortex_count the row of the wave there
CREST_COLUMNS = (('crests_around', '1'), ('crest_share', '1'), ('node_circles', '1'))
PAIR_COLUMNS = (('resonance_at_rest', '1'), ('running_sense', '1'), ('solved_splitting', 'Hz'))
CREST_TEXT = ('crests_around: number of crests around the centre of each film part (azimuthal order), measured from the '
              'solved shape; in 3D around x, y or z, the one that sorts the waves best; an outline: its azimuthal_order. '
              'nan where the film is not round about it or less than 95 % of the wave is of one order: crest_share is '
              'the share of its strongest order. ')


def _resonance_table_result(session, solver, point, feature_spec, options):
    solve = solver.eigen_solve
    if solve is None:
        raise ResultNotSolved(f"resonance_table '{feature_spec.name}': not solved yet (run an eigenfrequency study)")
    rows, crests = [], resonance_crests(solver)
    columns = 3 if solver.static_space.kind == 'planar' else 2           # node circles on a plane only
    record = solver.splitting_record
    pairs = None if record is None or record.solve is not solve else record.pairs
    for index, resonance in enumerate(solve.resonances):
        mode = resonance.mode
        reference = 1.0 if point is None else complex(point.value(solver, mode.eta))
        wavelengths = solver.wavelength(resonance.frequency)
        rows.append([resonance.number, resonance.frequency, resonance.frequency_imag, resonance.q_factor,
                     mode.effective_mass(reference) * solver.mirror_factor,
                     mode.zero_point_thickness(reference) / math.sqrt(solver.mirror_factor), float(wavelengths.mean()),
                     solver.elements_per_wavelength(resonance.frequency, mode), mode.equipartition_error,
                     mode.residual])
        if solver.wall_motion is not None:                 # joint modes with a vibrating solid (wall_motion.py)
            strongest, bare = solver.wall_motion.strongest(mode), solver.solid_modes
            moved = solver.wall_motion.largest_displacement(mode)
            rows[-1] += [mode.solid_share, int(bare.numbers[strongest]),
                         resonance.frequency - float(bare.frequencies[strongest]),
                         moved / abs(reference) if reference else math.inf]
        if solver.corner_turn is not None:
            rows[-1].append(solver.corner_share(mode))
        if crests is not None:
            order, circles = crests.orders[index], crests.circles[index]
            rows[-1] += [math.nan if order is None else order, crests.shares[index],
                         math.nan if circles is None else circles][:columns]
        if pairs is not None:
            rows[-1] += pairs.get(resonance.number, (math.nan,) * 3)
    normalisation = ('largest thickness change' if point is None
                     else f"thickness change at the point '{feature_spec.selection[0]}'")
    if point is None and solver.wall_motion is not None:
        normalisation = 'larger of thickness change and displacement of the solid under the film'
    if solver.azimuthal_order:
        normalisation += '; wave travelling around the axis (a standing wave has half the effective mass)'
    if solver.mirror_factor != 1.0:
        normalisation += f'; mass of the whole film, {solver.mirror_factor:g} x the drawn part (mirror planes)'
    units = dict(RESONANCE_COLUMNS + (SOLID_COLUMNS if solver.wall_motion is not None else ())
                 + (CORNER_COLUMNS if solver.corner_turn is not None else ())
                 + (CREST_COLUMNS[:columns] if crests is not None else ())
                 + (PAIR_COLUMNS if pairs is not None else ()))
    if session.spec.dimensions == 1:
        units['effective_mass'] = 'kg/m'       # per metre across
        normalisation += '; zero-point thickness of a strip 1 m across'
    return {'kind': 'table', 'columns': list(units), 'units': list(units.values()), 'rows': rows,
            'normalisation': normalisation,
            'target_frequency': solve.info['target_frequency'], 'band': solve.info.get('band'),
            'selected_resonance': solver.selected_resonance,
            'azimuthal_order': solver.azimuthal_order, 'crest_axis': '' if crests is None else crests.axis,
            'warnings': list(solve.info['warnings']),
            'notes': [text for text in (solve.info.get('searched_text'), *solver.wall_notes()) if text]}


FILM_COLUMNS = (('part', '1'), ('area', 'm^2'), ('volume', 'm^3'), ('thickness_min', 'm'), ('thickness_mean', 'm'),
                ('thickness_max', 'm'), ('atomic_layers', '1'), ('superfluid_fraction', '1'), ('third_sound_speed', 'm/s'),
                ('healing_length', 'm'), ('crossover_wavelength', 'm'), ('chemical_potential', 'm^2/s^2'))


def _film_table_result(session, solver, runtime, feature_spec, options):
    units = dict(FILM_COLUMNS)
    if session.spec.dimensions == 1:
        units.update(area='m', volume='m^2')   # per metre across
    return {'kind': 'table', 'columns': list(units), 'units': list(units.values()),
            'rows': [[part[name] for name in units] for part in solver.film_parts()],
            'temperature': solver.helium.temperature}


def _apply_film_profile(ctx, solver, feature_spec, values, selection):
    return int(values['part'])


def _film_profile_result(session, solver, part, feature_spec, options):
    profile = solver.arc_profile(part)
    points, eta = profile['points'], profile['eta']
    series = {'thickness': profile['thickness'], 'x': points[:, 0]}
    if points.shape[1] > 1:
        series['y'] = points[:, 1]
    if eta is not None:
        series.update(eta_re=eta.real.copy(), eta_im=np.imag(eta).copy(), eta_abs=np.abs(eta))
    return {'kind': 'xy', 'x': profile['arc_length'], 'x_label': 'Distance along the film', 'x_unit': 'm',
            'y_label': f'film ({solver.shown_label()})', 'series': series, 'series_units': dict.fromkeys(series, 'm'),
            'closed': profile['closed'], 'part': part}


# ---- validation of single features ----
def _validate_film(vctx, physics_spec, feature_spec, values):
    """Without a typed coefficient the selected objects need a material that may give one."""
    if values['alpha_vdw'] is not None:
        return []
    if any(properties is None or properties.get(ALPHA_ARRAY) is not None
           for _, properties, _ in selected_material_data(vctx.spec, unresolved=True)):
        return []
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  'no material with a selection has a van der Waals coefficient: type alpha_vdw [m^5/s^2] here, or give '
                  'the coated object a material that has it (silica, silicon, calcium fluoride)')]


def _validate_eigen_result(vctx, physics_spec, feature_spec, values):
    if vctx.study_type in EIGEN_STUDIES:
        return validate_points_inside(vctx, physics_spec, feature_spec, values)
    return [Issue('warning', feature_path(physics_spec, feature_spec),
                  f"filled only by {' and '.join(EIGEN_STUDIES)} studies (this model runs {vctx.study_type}): its result "
                  'will be missing')]


def _validate_probe(vctx, physics_spec, feature_spec, values):
    issues = validate_points_inside(vctx, physics_spec, feature_spec, values)
    if vctx.study_type != FREQUENCY_RESPONSE_STUDY:
        issues.append(Issue('warning', feature_path(physics_spec, feature_spec),
                            f'records the {FREQUENCY_RESPONSE_STUDY} study only (this model runs {vctx.study_type}): its '
                            'result will be empty'
                            + (' (use thickness_history)' if vctx.study_type == TIME_DEPENDENT_STUDY else '')))
    return issues


def _validate_drive(vctx, physics_spec, feature_spec, values):
    if vctx.study_type == FREQUENCY_RESPONSE_STUDY:
        return []
    return [Issue('info', feature_path(physics_spec, feature_spec),
                  f'has no effect in this study: it drives the film in a {FREQUENCY_RESPONSE_STUDY} study'
                  + (' (in time: ' + ('heat_signal)' if feature_spec.type == HEAT_DRIVE_FEATURE else 'pressure_signal)')
                     if vctx.study_type == TIME_DEPENDENT_STUDY else ''))]


# ---- features ----
_ALPHA_PARAM = Param(
    'alpha_vdw', 'float', None, label='Van der Waals coefficient', unit='m^5/s^2', min=0.0, min_exclusive=True,
    optional=True, field_dependent=True,
    help='Attraction of the solid under this film (chemical potential per mass -alpha_vdw / h^3), instead of the '
         "coefficient of the objects' material. May depend on x, y (r, z; 3D: x, y, z), one value per mesh element, as "
         "in a material. Empty: the material's.",
    tip='How strongly the solid pulls the film onto its surface.\n\nEmpty: taken from the material.')
_LOAD_PARAMS = (
    Param('pressure', 'float', 0.0, label='Pressure', unit='Pa', field_dependent=True,
          help='Pressing on the film surface towards the solid; may depend on x, y (r, z; 3D: x, y, z).',
          tip='Pressure pushing the film surface onto the solid.'),
    Param('potential', 'float', 0.0, label='Potential per mass', unit='m^2/s^2', field_dependent=True,
          help='Potential energy per mass of helium at the film surface, added to pressure / density: the film avoids '
               'high values. May depend on x, y (r, z; 3D: x, y, z).',
          tip='Potential energy of the helium per mass: it flows to where this is low.'),
)
_PHASE_PARAM = Param('phase', 'float', 0.0, label='Phase', unit='deg', help='Of the drive, exp(+j omega t).',
                     tip='Phase shift of this drive in degrees.')
_PART_PARAM = Param('part', 'int', 1, label='Film part', min=1,
                    help='Number of the connected film part, as in the film_table.',
                    tip='Which piece of film, when the drawing holds several separate ones.')


def film_feature(params=(), apply=_apply_film, **texts):
    """The 'film' FeatureType with a family's own further params."""
    return FeatureType(FILM_FEATURE, 'Helium film', 'domain_condition', 'domain', params=(*params, _ALPHA_PARAM),
                       apply=apply, validate=_validate_film, grids=FILM_GRIDS, **texts)


def held_edge_feature(allow_interior):
    return FeatureType(
        HELD_EDGE_FEATURE, 'Held edge', 'boundary_condition', 'boundary', allow_interior=allow_interior,
        summary='Holds the film surface still along an edge. Other edges are free: no helium crosses them, but the '
                'surface moves up and down.',
        description='Waves only: eta = 0 and phi = 0 on the film points of the selected edges, as on a mirror line of an '
                    'odd wave or where the film meets a large reservoir. The film at rest is not changed. Without it an '
                    'edge is free: no flux and d eta / dn = 0, the right condition where a film ends or on the mirror '
                    'line of an even wave.',
        apply=_apply_held_edge, grids=FILM_GRIDS)


LOAD_FEATURES = (
    FeatureType('static_load', 'Steady pressure or potential', 'domain_condition', 'domain', params=_LOAD_PARAMS,
                summary='A steady push on the film surface, for example from light, a gas flow or an electric field: the '
                        'film becomes thinner there.',
                description='Adds pressure / density + potential [m^2/s^2] to the potential of the static film equation '
                            '-alpha / h^3 + g z + V - (sigma / rho) lap h = mu_0 on the film of the selected objects.',
                apply=_apply_static_load, grids=FILM_GRIDS),
    FeatureType('pressure_drive', 'Oscillating pressure or potential', 'source', 'domain',
                params=(*_LOAD_PARAMS, _PHASE_PARAM),
                summary='A push on the film surface that oscillates at the frequencies of a frequency response study.',
                description='Peak amplitude of a pressure [Pa] and / or potential per mass [m^2/s^2] on the film of the '
                            'selected objects, F_phi = -rho V. A uniform one over a whole closed film moves nothing: the '
                            'helium has nowhere to go. On a vibrating solid (coupling solid_superfluid_motion) the '
                            'film hands the pressure on to the solid; a potential is refused there.',
                apply=_apply_pressure_drive, validate=_validate_drive, grids=FILM_GRIDS),
    FeatureType(DAMPING_FEATURE, 'Linear damping', 'domain_condition', None,
                params=(Param('rate', 'float', 1.0, label='Damping rate', unit='1/s', min=0.0, min_exclusive=True,
                              help='Gamma in d phi/dt = ... - Gamma phi: energy decays as exp(-Gamma t), Q = omega / '
                                   'Gamma for every wave.',
                              tip='How fast the energy of every wave decays. The quality factor is 2 pi f over this '
                                  'rate.'),),
                summary='Damps every wave at a given rate, for example a measured one.',
                description='A friction term on the superfluid velocity, uniform over the film (and the helium in '
                            'inner corners with corner_helium). A number put in, not a '
                            'model of the cause (film_temperature with evaporation models one). On a vibrating solid it acts on the '
                            'superflow relative to the wall. An eigenfrequency study then '
                            'needs target_frequency > 0.',
                apply=_apply_linear_damping, grids=FILM_GRIDS),
)
RESULT_FEATURES = (
    FeatureType('film_probe', 'Thickness probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                result_kind='xy',
                summary='Records how much the film thickness oscillates at a point of the film, for every frequency of a '
                        'frequency response.',
                description='Series eta_re, eta_im, eta_abs [m], eta_phase [rad] vs frequency [Hz]; a lorentz_fit of '
                            'eta_abs*eta_abs gives Q. The point must lie on the film (an outline: a point object drawn on '
                            'the coated face).',
                apply=_apply_film_probe, result=_film_probe_result, validate=_validate_probe, grids=FILM_GRIDS),
    FeatureType('resonance_table', 'Resonance table', 'monitor', 'point', object_kinds=('point',), min_entities=0,
                max_entities=1, result_kind='table',
                summary="Lists the waves found by an 'Eigenfrequency' study: frequency, quality factor, effective mass and "
                        'zero-point thickness.',
                description='Nearest target_frequency first: resonance_number, frequency, frequency_imag (> 0 decays) '
                            '[Hz], q_factor (inf undamped), effective_mass [kg] and zero_point_thickness sqrt(hbar / (2 '
                            'm omega)) [m] for the largest thickness change (with a point selected: the change there; a '
                            '1D model: mass per metre across [kg/m], zero-point thickness of a strip 1 m across), '
                            'wavelength [m] of a plane wave of that frequency (mean over the film), '
                            'elements_per_wavelength (the coarsest place that the wave moves), equipartition_error '
                            '|kinetic - surface| / (kinetic + surface energy) (a check: about 0 for an undamped film '
                            'at rest) and residual of the eigen solve. At azimuthal order m >= 1 the mass is that of '
                            'the travelling wave. With the '
                            'coupling solid_superfluid_motion also solid_share (kinetic and elastic energy of the solid / '
                            'total), solid_mode (resonance_number of the strongest mode of the bare solid in its own '
                            'table), shift_from_solid [Hz] (frequency minus that of solid_mode) and solid_displacement '
                            '(largest displacement anywhere in the solid per metre of the motion the masses are for; x '
                            'zero_point_thickness: its zero-point motion); masses are then for the larger of thickness '
                            'change and displacement of the solid under the film (with a point: the thickness change '
                            'there). With corner_helium also '
                            'corner_share (energy of the helium in inner corners / total). '
                            f'{CREST_TEXT}node_circles: circles on which the wave stands still, on one round flat film '
                            '(else nan). With vortex_splitting or vortex_count also resonance_at_rest (its row there), '
                            'running_sense (1: the counter-clockwise wave of the pair, -1: the clockwise one) and '
                            'solved_splitting [Hz] of the pair; nan: no row there.',
                apply=_apply_resonance_table, result=_resonance_table_result, validate=_validate_eigen_result,
                grids=FILM_GRIDS),
    FeatureType('film_table', 'Film table', 'monitor', None, result_kind='table',
                summary='The film at rest: thickness, volume, speed of third sound and the lengths that matter.',
                description='One row per connected film part: area, volume (a 1D model: per metre across), smallest, mean '
                            'and largest thickness, atomic layers of the mean, superfluid fraction, third sound speed '
                            'sqrt(3 (rho_s / rho) alpha / h^3), healing length sqrt(sigma / (rho f)), crossover '
                            'wavelength (shorter ripples are driven by surface tension) (area means) and chemical '
                            'potential. Free surfaces of filled volumes join the films around them into one part and add '
                            'their meniscus to its volume, nothing to the other columns; the helium inside is the scalar '
                            'bulk_volume.',
                result=_film_table_result, grids=FILM_GRIDS),
)
PROFILE_FEATURE = FeatureType(
    'film_profile', 'Profile along the film', 'monitor', None, params=(_PART_PARAM,), result_kind='xy',
    summary='Thickness and wave amplitude along the film, from one end of it to the other.',
    description='Exact nodal values against arc length [m] for one film part (1D models and outlines): thickness, x and y '
                '(r and z) of the points, and of the shown wave eta_re, eta_im, eta_abs [m] (a resonance: largest value '
                '1 m).',
    apply=_apply_film_profile, result=_film_profile_result, grids=FILM_GRIDS)


# ---- validation of the physics ----
def study_values(spec, registry, parameters) -> dict:
    """Resolved settings of the model's study ({} when they do not resolve: reported by validate)."""
    study = spec.study
    try:
        return resolve_values(registry.study_type(study.type).params,
                              study.settings if isinstance(study.settings, dict) else {}, parameters)
    except (KeyError, ValueError, TypeError):
        return {}


def wanted_resonances(study) -> int:
    """Film waves a study asks for (its resolved settings: n_resonances, or n_mechanical_modes beside a light solve)."""
    return int(study.get('n_resonances') or study.get('n_mechanical_modes') or 1)


def band_searched(study) -> bool:
    """The study (its resolved settings) finds every wave of a band."""
    return study.get('search') == 'band'


def enabled(physics_spec, *names) -> list:
    """Enabled features of these types."""
    return [feature for feature in physics_spec.features if feature.enabled and feature.type in names]


def on_vibrating_solid(vctx, physics_spec) -> bool:
    """The film moves with a solid (an enabled coupling solid_superfluid_motion)."""
    return any(coupling.enabled and coupling.type == MOTION_COUPLING and coupling.target == physics_spec.name
               for coupling in vctx.spec.couplings)


def _beside_solid_issues(vctx, physics_spec, values) -> list:
    """An info for each solid whose vibrations the study solves beside those of its film, without the coupling that
    joins them. Waves of different azimuthal order do not move each other: nothing is missing there."""
    in_time = vctx.study_type == TIME_DEPENDENT_STUDY
    if (not (in_time or vctx.study_type in (*EIGEN_STUDIES, FREQUENCY_RESPONSE_STUDY))
            or not solves_waves(vctx, physics_spec) or on_vibrating_solid(vctx, physics_spec)):
        return []
    coated = {name for _, entities in enabled_feature_entities(vctx, physics_spec, (FILM_FEATURE,))
              for name in entities}
    elastic = any(properties is None or any(properties.get(name) is not None for name in ('youngs_modulus', 'c11'))
                  for material, properties, _ in selected_material_data(vctx.spec, unresolved=True)
                  if not coated.isdisjoint((*expand_entities(vctx.spec, material.selection), 'all')))
    issues = []
    for solid in vctx.spec.physics if elastic else ():
        if solid.type != _SOLID_OF.get(physics_spec.type) or not solves_waves(vctx, solid):
            continue
        settings = vctx.values(vctx.registry.physics_type(solid.type).settings, solid.settings)
        if settings is None or physics_spec.type == AXISYMMETRIC_TYPE_NAME and (
                settings['geometry'] != 'axisymmetric' or settings['azimuthal_order'] != values['azimuthal_order']):
            continue
        if in_time and settings['time_integration'] == 'quasi_static':
            issues.append(Issue('info', ('physics', physics_spec.name), (
                f"'{solid.name}' does not vibrate under this film: it has no inertia in this run (time_integration "
                'quasi_static). Nor does it feel the helium, or move the film: a run in time cannot join them')))
            continue
        issues.append(Issue('info', ('physics', physics_spec.name), (
            f"'{solid.name}' vibrates under this film, but the two are solved apart: the helium does not load the "
            'solid and the solid does not move the film. ' + (
                'A run in time cannot join them' if in_time else
                f"The coupling {MOTION_COUPLING} ('{solid.name}' to '{physics_spec.name}') solves them together"))))
    return issues


def film_fields(physics_spec) -> int:
    """Unknowns per film point in the wave studies: thickness, potential and, with film_temperature, the temperature."""
    return 3 if enabled(physics_spec, FILM_TEMPERATURE_FEATURE) else 2


def solves_waves(vctx, physics_spec) -> bool:
    """Whether the study solves this film for waves, not only at rest (a background physics; a film without
    optomechanical_coupling beside the light)."""
    return vctx.spec.study.solves(physics_spec.name) and (
        vctx.study_type not in OPTOMECHANICAL_STUDIES or bool(enabled(physics_spec, COUPLING_FEATURE)))


def film_validation(vctx, physics_spec, values, order_m=0) -> list:
    """Issues every film type checks; order_m: azimuthal order."""
    path = ('physics', physics_spec.name)
    issues = []
    if not scipy_available():
        issues.append(Issue('error', path, 'the film solves on the host with scipy (sparse factorisations, ARPACK), which '
                                           'is not installed: pip install scipy'))
    if not enabled(physics_spec, FILM_FEATURE):
        issues.append(Issue('error', path, f"nothing carries the film: add a '{FILM_FEATURE}' feature on the coated "
                                           'objects'))
    if values['filling'] == PRESSURE_RATIO and not (values['temperature'] > 0.0 and values['pressure_ratio'] < 1.0):
        issues.append(Issue('error', path, 'a film in equilibrium with gas needs a temperature > 0 and a pressure_ratio '
                                           'below 1 (at 1 the film grows without limit)'))
    if values['filling'] == RESERVOIR_HEIGHT and not values['gravity'] > 0.0:
        issues.append(Issue('error', path, 'a film fed from a bath needs gravity > 0: its thickness follows from the '
                                           'height above the level'))
    issues += _amount_issues(vctx, physics_spec, values, path)
    temperature, transition = float(values['temperature']), helium_data.LAMBDA_TEMPERATURE
    if values['helium_properties'] == BY_TEMPERATURE and transition - temperature < NEAR_TRANSITION:
        fraction = float(helium_data.superfluid_fraction(temperature))
        issues.append(Issue('warning', path, (
            f'{temperature:g} K is close to the superfluid transition of bulk helium ({transition:.4g} K). The run takes the '
            f'superfluid fraction of bulk helium ({fraction:.2g}), but in a film it is smaller and vanishes at a lower '
            'temperature, the lower the thinner the film: this one may not be superfluid at all. Lower the temperature, or '
            'type a measured fraction (helium_properties typed)')))
    study, waves = vctx.study_type, solves_waves(vctx, physics_spec)
    if waves and study in EIGEN_STUDIES and not values['target_frequency'] > 0.0:
        damped = enabled(physics_spec, *DAMPING_FEATURES)
        if damped:
            issues.append(Issue('error', path, f"'{damped[0].name}' ({damped[0].type}) needs target_frequency > 0 in an "
                                               'eigen solve: at 0 Hz the damped film has relaxations, not waves'))
    if waves and study in EIGEN_STUDIES and band_searched(study_values(vctx.spec, vctx.registry, vctx.parameters)):
        issues += [Issue('error', feature_path(physics_spec, feature), NEAREST_ONLY)
                   for feature in enabled(physics_spec, *NEAREST_FEATURES)[:1]]
    if waves and study == FREQUENCY_RESPONSE_STUDY and not (
            enabled(physics_spec, *DRIVE_FEATURES) or on_vibrating_solid(vctx, physics_spec)):
        issues.append(Issue('error', path, 'nothing drives the film: a frequency response study needs a '
                                           f"{' or '.join(DRIVE_FEATURES)} feature"))
    issues += resolution_issues(vctx, physics_spec, values, path, order_m)
    return issues + _beside_solid_issues(vctx, physics_spec, values)


def factor_size_issues(vctx, physics_spec, values, path, points=None, where='film on every triangle') -> list:
    """The host SuperLU size rule of a film on every triangle, or of `points` film points described by `where` (film_fields
    unknowns per film point in the wave studies)."""
    mesh = vctx.mesh
    if mesh is None or (points is None and mesh.kind != TRIANGLE_MESH):
        return []
    role = 'eigen' if vctx.study_type in EIGEN_STUDIES else 'linear'
    setting = 'factorization' if role == 'eigen' else 'back_end'
    if points is None:
        points = int(mesh.n_nodes) + (int(mesh.n_edges) if element_order(values) == 2 else 0)
    waves = vctx.study_type in EIGEN_STUDIES + (FREQUENCY_RESPONSE_STUDY, TIME_DEPENDENT_STUDY)
    unknowns = points * (film_fields(physics_spec) if waves else 1)
    if not superlu_sized(vctx, physics_spec, unknowns, role,
                         symmetric=not enabled(physics_spec, *DAMPING_FEATURES)):
        return []
    text = f'up to ~{unknowns:,} unknowns ({where})'
    remedy = (f"set {setting} 'cudss' in the film's {role} solver (GPU), coarsen the mesh or take "
              + host_library_remedy())
    if unknowns > SPLU_LIMIT_UNKNOWNS:
        return [Issue('error', path, f'{text} exceed the {SPLU_LIMIT_UNKNOWNS:,} limit of the host SuperLU factor: '
                                     f'its factors would fill the host memory; {remedy}')]
    if unknowns > SPLU_WARN_UNKNOWNS:
        return [Issue('warning', path, f'{text} exceed ~{SPLU_WARN_UNKNOWNS:,}, the practical size of the host '
                                       f'SuperLU factor; {remedy}')]
    return []


def _expected_dose(values, alpha):
    """helium_cell.CellState of resolved settings on a drawn film with one coefficient (None: several); ValueError."""
    given, helium = filling(values), helium_state(values)
    return dose_state(given.dose, given.value, alpha, values['retardation_length'], density=helium.density,
                      temperature=helium.temperature, gravity=float(values['gravity']))


def _amount_issues(vctx, physics_spec, values, path) -> list:
    """What is wrong with a gas pressure or a dose: errors, but a warning where it rests on a guessed coefficient (the
    run repeats the check with those of the mesh)."""
    kind = values['filling']
    if kind not in (GAS_PRESSURE, HELIUM_DOSE):
        return []
    typed = {plain_number(feature.params.get('alpha_vdw'), vctx.parameters)
             for feature in enabled(physics_spec, FILM_FEATURE)}
    certain = None not in typed
    try:
        if kind == GAS_PRESSURE:
            gas_deficit(float(values['gas_pressure']), float(values['temperature']))
            return []
        given = filling(values)                # what needs no coefficient
        given.dose.mass(given.value)
    except ValueError as error:
        return [Issue('error', path, str(error))]
    several = certain and len(typed) > 1
    alpha = None if several else _expected_alpha(vctx, physics_spec)
    if not several and not (alpha and alpha > 0.0):     # no film or no coefficient: reported there
        return []
    try:
        _expected_dose(values, alpha)
    except ValueError as error:
        return [Issue('error' if certain else 'warning', path, str(error))]
    return []


def _expected_alpha(vctx, physics_spec):
    """The first van der Waals coefficient found: of a film feature, else of a selected material; None without one, or
    where the features give it as an expression of the place only (the run knows it)."""
    typed = [feature.params.get('alpha_vdw') for feature in enabled(physics_spec, FILM_FEATURE)]
    alpha = next((number for value in typed if (number := plain_number(value, vctx.parameters))), None)
    if alpha is None and typed and None not in typed:
        return None
    return alpha or next((number for _, properties, _ in selected_material_data(vctx.spec)
                           if (number := plain_number(properties.get(ALPHA_ARRAY), vctx.parameters))), None)


def _expected_film(vctx, physics_spec, values):
    """(thickness [m], VanDerWaals) expected from the settings with the first coefficient found; None when unknown."""
    alpha = _expected_alpha(vctx, physics_spec)
    if not alpha or alpha < 0.0:
        return None
    law, kind = VanDerWaals(alpha, values['retardation_length']), values['filling']
    try:
        if kind == MEAN_THICKNESS:
            return float(values['mean_thickness']), law
        if kind == PRESSURE_RATIO:
            deficit = pressure_deficit(values['pressure_ratio'], values['temperature'])
        elif kind == RESERVOIR_HEIGHT:
            deficit = reservoir_deficit(values['reservoir_height'], values['gravity'])
        elif kind == GAS_PRESSURE:
            deficit = gas_deficit(values['gas_pressure'], values['temperature'])
        elif kind == HELIUM_DOSE:
            return _expected_dose(values, alpha).thickness, law
        elif kind == VOLUME:                   # the coated area is known to the run only
            return None
        else:
            raise NotImplementedError(f'superfluid film: no expected thickness for the filling {kind!r}')
        return float(law.equilibrium_thickness(deficit)), law
    except ValueError:                         # refused at its setting
        return None


def expected_healing_length(spec, physics_spec, values, parameters):
    """Healing length [m] of the film that the settings promise, over which it thins at a sharp edge; None where the
    film does not feel edges or its thickness is not known before a run."""
    from .laws import healing_length
    if not (values['surface_tension'] and values['wall_curvature']):
        return None
    model = SimpleNamespace(spec=spec, parameters=parameters)
    if values['filling'] == VOLUME:
        alpha, area = _expected_alpha(model, physics_spec), coated_area(spec, physics_spec, parameters)
        found = (float(values['volume']) / area, VanDerWaals(alpha, values['retardation_length'])) if (
            alpha and alpha > 0.0 and area > 0.0 and values['volume']) else None
    else:
        found = _expected_film(model, physics_spec, values)
    if found is None or not 0.0 < found[0] < math.inf:
        return None
    helium = helium_state(values)
    length = float(healing_length(found[0], found[1], helium.surface_tension, helium.density))
    return length if 0.0 < length < math.inf else None


def _film_box(vctx, physics_spec):
    """(size x, size y) [m] of the box around the coated objects (their overlap with nothing cut); None unknown."""
    boxes = []
    for _, entities in enabled_feature_entities(vctx, physics_spec, (FILM_FEATURE,)):
        for name in entities:
            shape = vctx.shapes.get(name)
            values = {} if shape is None else shape.values
            if {'x0', 'x1'} <= set(values):
                boxes.append((values['x0'], values['x1'], values.get('y0', 0.0), values.get('y1', 0.0)))
            elif {'cx', 'cy', 'r'} <= set(values):
                boxes.append((values['cx'] - values['r'], values['cx'] + values['r'],
                              values['cy'] - values['r'], values['cy'] + values['r']))
            elif vctx.domain_map is not None and (vctx.domain_map.line or not vctx.domain_map.mapped):
                # 'all' and other shapes: the window
                boxes.append(tuple(vctx.domain_map.extent()))
            else:
                return None
    if not boxes:
        return None
    x0, x1, y0, y1 = np.array(boxes).T
    return float(x1.max() - x0.min()), float(y1.max() - y0.min())


def coated_area(spec, physics_spec, parameters) -> float:
    """Expected area [m^2] of a film in a 3D model: the surface of each sphere and of the box around every other coated
    object, within the drawing (holes add to it, faces that touch or are not coated take from it); 0 when the geometry does
    not resolve."""
    from ...model.geometry import domain_object_boxes, domain_size_z, resolve_geometry, z_extent
    try:
        shapes = resolve_geometry(spec, parameters, errors={})
        size = (evaluate_scalar(spec.domain.size_x, parameters), evaluate_scalar(spec.domain.size_y, parameters),
                domain_size_z(spec, parameters))
    except (ValueError, KeyError, TypeError):  # reported by validate
        return 0.0
    if size[2] is None:                        # a 2D model, refused by the type
        return 0.0
    lists = [feature.selection for feature in enabled(physics_spec, FILM_FEATURE)]
    areas = {}
    for name, (x0, y0, x1, y1) in domain_object_boxes(spec, shapes, lists, skip_all=True):
        z0, z1 = z_extent(name, shapes)
        a, b, c = (max(min(high, limit) - max(low, 0.0), 0.0)
                   for low, high, limit in zip((x0, y0, z0), (x1, y1, z1), size))
        areas[name] = 2.0 * (a * b + b * c + c * a)
        if shapes[name].kind == 'sphere':
            areas[name] *= math.pi / 6.0       # pi d^2 against 6 d^2
    return float(sum(areas.values()))


def resolution_issues(vctx, physics_spec, values, path, order_m=0) -> list:
    """Elements per wavelength of the highest wave the study wants, from the full dispersion of the expected film: an
    error below LOST_ELEMENTS, a warning below FEW_ELEMENTS. The run repeats the check with the solved thickness."""
    mesh, expected = vctx.mesh, _expected_film(vctx, physics_spec, values)
    if mesh is None or expected is None or vctx.study_type not in EIGEN_STUDIES + (FREQUENCY_RESPONSE_STUDY,):
        return []
    if not solves_waves(vctx, physics_spec):
        return []
    thickness, law = expected
    helium = helium_state(values)
    study = study_values(vctx.spec, vctx.registry, vctx.parameters)
    wavenumber, wanted = 0.0, ''
    frequency = float(values['target_frequency']) if vctx.study_type in EIGEN_STUDIES else 0.0
    if vctx.study_type in EIGEN_STUDIES and band_searched(study):
        frequency = float(study['frequency_max'])
    if vctx.study_type == FREQUENCY_RESPONSE_STUDY and study:
        try:
            frequency = max(study_frequencies(study), default=float(values['target_frequency']))
        except ValueError:                     # reported by the study
            return []
    if frequency > 0.0:
        wavenumber = float(dispersion_wavenumber(2.0 * math.pi * frequency, thickness, law,
                                                 float(helium.superfluid_fraction(np.array(thickness))),
                                                 helium.surface_tension, helium.density))
        wanted = f'{frequency:.6g} Hz'
    elif vctx.study_type in EIGEN_STUDIES:
        count = wanted_resonances(study)
        if physics_spec.type == SURFACE_TYPE_NAME:
            box = (coated_area(vctx.spec, physics_spec, vctx.parameters), 1.0)       # only the area enters
        else:
            box = _film_box(vctx, physics_spec)
        if box is None or not box[0] > 0.0:
            return []
        if vctx.spec.dimensions == 1:
            wavenumber = count * math.pi / box[0]
        elif physics_spec.type == AXISYMMETRIC_TYPE_NAME:
            wavenumber = (count + 0.5 * order_m) * math.pi / box[0]
        elif box[1] > 0.0:
            wavenumber = math.sqrt(4.0 * math.pi * count / (box[0] * box[1]))    # Weyl's count of modes below k
        wanted = f'resonance {count} (estimated)'
    if not wavenumber > 0.0:
        return []
    size = float(np.diff(mesh.x_edges).min()) if mesh.kind == TENSOR_MESH else float(mesh.dx_min)
    elements, order = 2.0 * math.pi / wavenumber / size, element_order(values)
    if elements >= FEW_ELEMENTS[order]:
        return []
    text = (f'even the smallest mesh elements ({size:.3g} m) give only about {elements:.2g} elements per wavelength '
            f'({2.0 * math.pi / wavenumber:.3g} m) at {wanted} of a {thickness:.3g} m film; {FEW_ELEMENTS[order]:g} or '
            f"more are needed with {'quadratic' if order == 2 else 'linear'} elements: refine the mesh on the film")
    return [Issue('error' if elements < LOST_ELEMENTS else 'warning', path, text)]
