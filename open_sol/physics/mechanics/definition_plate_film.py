"""Model-layer pieces of the fluid film under a plate (plate_film.PlateFilm; definition_plate adds them to the plate
type): the features fluid_film, film_port, film_opening and film_monitor, their validation and the estimate items."""
from dataclasses import replace

import numpy as np

from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.constants import TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_CSR_ENTRY_BYTES
from ...core.monitors import probe_result
from ...model.schema import (FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue,
                             Param, feature_path, refusal_issue)
from ...solvers.direct_estimates import mesh_superlu_bytes
from .definition_common import plain_value
from .definition_structural_dynamics import node_values, time_function, time_param
from .plate_film import (FILM_FIELD_INFOS, FILM_IGNORED, MONITOR_UNITS, PORT_QUANTITIES, PORT_SOURCES, SIDES, VALVES,
                         FilmPort)

FILM_FEATURE, PORT_FEATURE = 'fluid_film', 'film_port'
OPENING_FEATURE, MONITOR_FEATURE = 'film_opening', 'film_monitor'
_PORT_FEATURES = (PORT_FEATURE, OPENING_FEATURE)
_FILM_FEATURES = (FILM_FEATURE, *_PORT_FEATURES, MONITOR_FEATURE)
_NEWTON_ITERATIONS = 6      # per solve or step (guess)
_LU_SCALE = 5.0             # LU of plate and film over a grid operator of the plate's unknowns (guess)
_FILM_ENTRIES_PER_NODE = 90   # entries of the joint matrix besides the plate's (guess)

_FILM_PARAMS = (
    Param('gap', 'float', 1e-4, label='Gap', unit='m', min=0.0, min_exclusive=True, field_dependent=True,
          help='Distance g0 > 0 between the undeformed plate and the fixed wall (may use x, y; read at the corners of '
               'each element, so a step between two features stays sharp).',
          tip='Height of the fluid channel between the plate and the wall while nothing moves. May vary over the '
              'plane, e.g. a deep chamber and a shallow valve seat.'),
    Param('viscosity', 'float', 1e-3, label='Viscosity', unit='Pa s', min=0.0, min_exclusive=True,
          help='Dynamic viscosity mu (Newtonian; the default is a round value for water at 20 C).',
          tip='How thick the fluid is; water has about 0.001 Pa s.'),
    Param('density', 'float', 1000.0, label='Density', unit='kg/m^3', min=0.0,
          help='Only for the checks of the left-out inertia (Reynolds number, kinetic and acceleration pressure); 0: '
               'no checks. It changes no result.',
          tip='Density of the fluid. It is only used to warn you when the flow is too fast for this model.'),
    Param('side', 'choice', 'below', label='Side of the plate', choices=tuple(SIDES),
          choice_labels=(('below', 'Below the plate (-z)'), ('above', 'Above the plate (+z)')),
          help="below: gap g0 + w, the film pushes the plate along +z; above: gap g0 - w, it pushes along -z. One side "
               'for all fluid_film features of a plate.',
          tip='On which side of the plate the fluid lies. Pressure in the fluid pushes the plate away from the wall.'),
)
_PRESSURE_SOURCE = (('source', ('pressure',)),)
_PORT_PARAMS = (
    Param('source', 'choice', 'pressure', label='Given quantity', choices=PORT_SOURCES,
          choice_labels=(('pressure', 'Pressure'), ('flow', 'Volume flow')),
          help='pressure: a reservoir at the given pressure (behind flow_resistance and valve); flow: a pump that '
               'pushes the given volume flow into the film.',
          tip='Pressure: the port is connected to a reservoir.\n\nVolume flow: a given flow is pushed in.'),
    replace(time_param('pressure', 'Pressure', 'Pa', 'Pressure of the reservoir relative to the pressure on the other '
                       'side of the plate (may use t; end of each time step).',
                       'Pressure outside the port, measured from the pressure on the dry side of the plate.'),
            visible_if=_PRESSURE_SOURCE),
    replace(time_param('volume_flow', 'Volume flow', 'm^3/s', 'source flow: flow into the film (> 0 in; may use t).',
                       'Flow pushed into the film; negative values suck fluid out.'),
            visible_if=(('source', ('flow',)),)),
    Param('flow_resistance', 'float', 0.0, label='Flow resistance', unit='Pa s/m^3', min=0.0,
          visible_if=_PRESSURE_SOURCE,
          help='R of the tube, valve or orifice between the reservoir and the film: inflow (pressure - P) / R with P '
               'the film pressure at the port; 0: the film has the reservoir pressure there. Of the drawn part of a '
               'mirrored model.',
          tip='Pressure drop per volume flow of what lies between the reservoir and the film, e.g. a tube. 0 means a '
              'direct connection.'),
    Param('valve', 'choice', 'none', label='Check valve', choices=VALVES, visible_if=_PRESSURE_SOURCE,
          choice_labels=(('none', 'None'), ('inflow', 'Lets fluid in only'), ('outflow', 'Lets fluid out only')),
          help='An ideal check valve in the flow resistance: R in its direction, R x closed_ratio against it (needs '
               'flow_resistance > 0).',
          tip='Makes the port let fluid pass in one direction only, as the inlet and outlet valve of a pump.'),
    Param('closed_ratio', 'float', 1e4, label='Resistance ratio closed / open', unit='1', min=1.0,
          visible_if=(('valve', ('inflow', 'outflow')),),
          help='How many times larger the flow resistance of the closed valve is (its leak).',
          tip='How well the valve closes: 10000 means that it leaks one ten-thousandth of the open flow.'),
)


# ---- runtime helpers ----
def _cells(ctx, selection) -> np.ndarray:
    return np.asarray(to_host(ctx.domain_mask(selection.entities)), dtype=bool).reshape(-1)


def _apply_film(ctx, solver, feature_spec, values, selection):
    mask = _cells(ctx, selection)
    mesh = solver.domain.mesh
    corners = np.asarray(mesh.points, dtype=np.float64)[mesh.triangles[mask][:, :3].astype(np.int64)]
    gap = np.zeros((mesh.n_elements, 3))
    gap[mask] = node_values(ctx, values['gap'], corners.reshape(-1, 2)).reshape(-1, 3)
    return solver.fluid_film().add_zone(feature_spec.name, mask, gap, values['viscosity'], values['density'],
                                        values['side'])


def _film_result(session, solver, zone, feature_spec, options):
    numbers = solver.fluid_film().zone_result(zone)
    columns = ('F_z', 'volume', 'minimum_gap', 'maximum_pressure', 'minimum_pressure')
    return {'kind': 'table', 'columns': ['feature', *columns], 'units': ['', 'N', 'm^3', 'm', 'Pa', 'Pa'],
            'rows': [[feature_spec.name, *(numbers[name] for name in columns)]], **numbers}


def _apply_port(ctx, solver, feature_spec, values, selection):
    flow = values['source'] == 'flow'
    if feature_spec.type == OPENING_FEATURE:
        where = {'cells': _cells(ctx, selection)}
    else:
        where = {'edges': ctx.boundary_edges(selection.entities)}
    valve = 'none' if flow else values['valve']
    return solver.fluid_film().add_port(FilmPort(
        feature_spec.name, values['source'], time_function(ctx, values['volume_flow' if flow else 'pressure']),
        resistance=0.0 if flow else float(values['flow_resistance']), valve=valve,
        closed_ratio=1.0 if valve == 'none' else float(values['closed_ratio']), **where))


def _port_result(session, solver, port, feature_spec, options):
    solver.fluid_film().volume()   # raises before a solve
    numbers = {'film_side_pressure': port.pressure, 'inflow': port.flow, 'inflow_volume': port.volume}
    return {'kind': 'table', 'columns': ['feature', *numbers], 'units': ['', 'Pa', 'm^3/s', 'm^3'],
            'rows': [[port.name, *numbers.values()]], **numbers}


def _apply_monitor(ctx, solver, feature_spec, values, selection):
    return solver.fluid_film().add_monitor(values['quantity'], values['port'])


def _monitor_result(session, solver, monitor, feature_spec, options):
    return probe_result(monitor, unit=MONITOR_UNITS[monitor.field_component])


# ---- validation ----
def _enabled(physics_spec, *types) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type in types]


def _validate_port(vctx, physics_spec, feature_spec, values):
    if values['source'] == 'flow' or values['valve'] == 'none':
        return []
    if plain_value(values['flow_resistance'], vctx.parameters) == 0.0:
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      f"{feature_spec.type} '{feature_spec.name}': a check valve needs flow_resistance > 0 (its flow "
                      'resistance when open)')]
    return []


def _validate_monitor(vctx, physics_spec, feature_spec, values):
    if values['quantity'] not in PORT_QUANTITIES:
        return []
    names = [feature.name for feature in _enabled(physics_spec, *_PORT_FEATURES)]
    if values['port'] in names:
        return []
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  f"film_monitor '{feature_spec.name}': '{values['port']}' is no film_port or film_opening of "
                  f"'{physics_spec.name}' (there: {', '.join(names) or 'none'})")]


def film_issues(vctx, physics_spec, settings_values) -> list:
    """Issues of the fluid film of a plate physics as a whole (vctx: its background_context)."""
    path = ('physics', physics_spec.name)
    films = _enabled(physics_spec, FILM_FEATURE)
    issues = []
    if not films:
        for feature in _enabled(physics_spec, *_PORT_FEATURES, MONITOR_FEATURE):
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f"{feature.type} '{feature.name}' needs a fluid_film"))
        for feature in _enabled(physics_spec, 'plate_probe'):
            if (feature.params or {}).get('component') in FILM_FIELD_INFOS:
                issues.append(Issue('error', feature_path(physics_spec, feature),
                                    f"'{feature.params['component']}' is a field of the fluid film: add a fluid_film"))
        return issues
    sides = {(feature.params or {}).get('side', 'below') for feature in films}
    if len(sides) > 1:
        issues.append(Issue('error', path, 'the fluid_film features lie on both sides of the plate: one side only '
                                           '(give the other side a pressure)'))
    if vctx.study_type == TIME_DEPENDENT_STUDY:
        if settings_values.get('time_integration') != 'quasi_static':
            issues.append(Issue('error', path, 'a plate with a fluid_film needs time_integration quasi_static: the '
                                               'moving fluid is usually heavier than the plate, and its inertia is not '
                                               'modelled, so inertia of the plate alone would give wrong vibrations'))
    elif vctx.study_type == FREQUENCY_RESPONSE_STUDY:
        issues.append(Issue('error', path, 'a frequency_response of the plate cannot include its fluid_film (the '
                                           'inertia of the fluid, usually heavier than the plate, is not modelled): '
                                           'remove the fluid_film features'))
    elif vctx.study_type != STATIONARY_STUDY:
        issues.append(refusal_issue(vctx.spec, path, f'the {vctx.study_type} study of the plate does not include its '
                                                     'fluid_film', FILM_IGNORED))
    elif not any((feature.params or {}).get('source', 'pressure') == 'pressure'
                 for feature in _enabled(physics_spec, *_PORT_FEATURES)):
        issues.append(Issue('error', path, 'the fluid film has no film_port or film_opening with a given pressure, so '
                                           'its stationary pressure is undefined'))
    return issues


# ---- features ----
_PORT_TEXT = (" Result 'table' (and extras) of the last solve or time step: film_side_pressure [Pa], inflow [m^3/s] "
              '(> 0 into the film; the consistent nodal flux of the finite elements, so all ports together give the '
              'change of the film volume) and inflow_volume [m^3], the inflow summed over the time steps so far (0 in '
              'a stationary study).')
FILM_FEATURE_TYPES = (
    FeatureType(
        FILM_FEATURE, 'Fluid film', 'domain_condition', 'domain', params=_FILM_PARAMS, result_kind='table',
        summary='Fills the gap between the plate and a fixed wall with a flowing liquid: its pressure bends the plate, '
                'and the bent plate changes the flow (fluid-structure interaction in micropumps, valves and flow '
                'sensors).',
        description='Incompressible lubrication film (Reynolds equation): flow per width q = -h^3 / (12 mu) grad p, '
                    'dh/dt + div q = 0, gap h = g0 + w (side below), solved together with the plate in one Newton '
                    'system. Studies: stationary, and time_dependent with time_integration quasi_static (backward '
                    'Euler from the undeformed plate; the displaced volume counts exactly). Pressures are relative to '
                    'the other side of the plate. Edges of the film without a film_port are closed walls (symmetry '
                    'planes too). Film elements without plate material keep their drawn gap: rigid channels. Several '
                    'features set different gaps or liquids; the last one wins where they overlap. Valid for gaps much '
                    'smaller than the lateral size, slopes much below 1 and laminar flow; left out: inertia of the '
                    'fluid (warned about by means of density), compressibility (use it for a gas only when the '
                    'pressure differences are small against the ambient pressure), slip, shear stress on the plate, '
                    'and contact: a gap that closes ends the run. Flow around a body standing across a wide channel is '
                    "no film. Result 'table' (and extras) over the selected domains: F_z [N] on the plate, volume "
                    '[m^3], minimum_gap [m], maximum_pressure and minimum_pressure [Pa].',
        apply=_apply_film, result=_film_result, grids=(TRIANGLE_MESH,)),
    FeatureType(
        PORT_FEATURE, 'Film port', 'boundary_condition', 'boundary', params=_PORT_PARAMS, result_kind='table',
        summary='Lets fluid in or out of the film along an edge: a given pressure or flow, optionally through a flow '
                'resistance or a check valve.',
        description='The selected edges (outer faces, object outlines) beside the fluid_film share one pressure P: the '
                    'reservoir pressure itself, or with flow_resistance R the one at which (pressure - P) / R flows '
                    'in, or the one that a given volume_flow needs. Ports must not touch each other.' + _PORT_TEXT,
        apply=_apply_port, result=_port_result, validate=_validate_port, grids=(TRIANGLE_MESH,)),
    FeatureType(
        OPENING_FEATURE, 'Film opening', 'domain_condition', 'domain', params=_PORT_PARAMS, result_kind='table',
        summary='A hole in the wall under the plate through which fluid enters or leaves the film.',
        description='As film_port, but on domains of the fluid_film: the film has one pressure P over the whole '
                    'opening, which pushes on the plate there (the area on which the inlet pressure lifts a valve '
                    'plate). The gap under the opening does not matter; the selection needs a fluid_film.' + _PORT_TEXT,
        apply=_apply_port, result=_port_result, validate=_validate_port, grids=(TRIANGLE_MESH,)),
    FeatureType(
        MONITOR_FEATURE, 'Film monitor', 'monitor', None, result_kind='timeseries',
        params=(Param('quantity', 'choice', 'port_flow', label='Quantity', choices=tuple(MONITOR_UNITS),
                      choice_labels=(('port_flow', 'Flow into a port'), ('port_volume', 'Volume let in by a port'),
                                     ('port_pressure', 'Film pressure at a port'), ('film_volume', 'Film volume'),
                                     ('minimum_gap', 'Smallest gap'), ('film_force', 'Force on the plate')),
                      help='port_flow [m^3/s], port_volume [m^3] (summed inflow, for the pumped volume per cycle) and '
                           'port_pressure [Pa] of the port named by port; film_volume [m^3], minimum_gap [m] and '
                           'film_force [N along +z] of the whole film.',
                      tip='Which quantity to record.'),
                Param('port', 'str', '', label='Port', visible_if=(('quantity', PORT_QUANTITIES),),
                      help='Name of the film_port or film_opening feature of a port quantity.',
                      tip='Name of the port whose flow, volume or pressure is recorded.')),
        summary='Records a flow, a pumped volume, a pressure, the smallest gap or the force of the film.',
        description="Result 'timeseries': one sample per stationary solve or time step (t = the end of the step).",
        apply=_apply_monitor, result=_monitor_result, validate=_validate_monitor, grids=(TRIANGLE_MESH,)),
)


# ---- estimates ----
def film_memory_items(physics_spec, mesh) -> tuple:
    if not _enabled(physics_spec, FILM_FEATURE):
        return ()
    nodes = int(mesh.n_nodes)
    return (('plate: fluid film, joint matrices and SuperLU factor (host, counted fill)',
             4 * _FILM_ENTRIES_PER_NODE * nodes * FLOAT64_CSR_ENTRY_BYTES
             + mesh_superlu_bytes(mesh, 1, 4 * nodes, _FILM_ENTRIES_PER_NODE * nodes, components=4)),)


def film_time_items(physics_spec, mesh, stepping) -> tuple:
    """Newton iterations of one stationary solve or of every time step (counts guessed)."""
    if not _enabled(physics_spec, FILM_FEATURE):
        return ()
    nodes = int(mesh.n_nodes)
    work = (te.HostLU(4 * nodes, dimensions=2, scale=_LU_SCALE), te.PythonCalls(150),
            te.HostStream(20 * FLOAT64_CSR_ENTRY_BYTES * _FILM_ENTRIES_PER_NODE * nodes))
    text = f'plate: about {_NEWTON_ITERATIONS} Newton iterations with the fluid film'
    if stepping:
        return (te.TimeItem(f'{text} per time step', 'step', float(_NEWTON_ITERATIONS), 'guess', work, per_step=True),)
    return (te.TimeItem(text, 'solve', float(_NEWTON_ITERATIONS), 'guess', work),)
