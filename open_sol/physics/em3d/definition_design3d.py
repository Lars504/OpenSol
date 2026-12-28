"""Model features 'design_region', 'shape_region' and 'adjoint_objective' of em_fdtd_3d (3D inverse design in the time
domain: the optimization study varies per-cell or, z-extruded, per-column densities or the parameters of an outline;
fdtd_adjoint3d gives J and its adjoint gradient at every design wavelength from one forward and one adjoint pulse per
output port): params, apply, results, validation and estimates; definition.py appends FDTD_DESIGN_FEATURES. The
tetrahedral twin of the densities is definition_fem_design3d."""
import math
from dataclasses import replace

import numpy as np

from ...core.constants import C0
from ...core.design_density import DESIGN_FEATURE_TYPES, design_region_result
from ...core.domain import containing_cell
from ...core.memory_estimate import (BOOL_BYTES, COMPLEX64_BYTES, COMPLEX128_BYTES, FLOAT32_BYTES, FLOAT64_BYTES,
                                     MemoryEstimate)
from ...core.shape_map import shape_region_result
from ...model.definition_helpers import optimization_evaluations, plain_number, selected_material_data
from ...model.definition_shape import (SHAPE_DESCRIPTION, SHAPE_PARAMS, SHAPE_REGION, SHAPE_SUMMARY, model_reach,
                                       shape_outline, validate_shape)
from ...model.geometry import expand_entities
from ...model.schema import (OPTIMIZATION_STUDY, PORT_SWEEP_STUDY, FeatureType, Issue, Param, feature_path,
                             subpixel_smoothing_physics)
from ..em.definition_common import _monitor_wavelengths, _q_accum_referenced, object_result
from ..em.definition_design import _PARAMS as _PLANAR_DESIGN_PARAMS
from ..em.definition_sparameters import _feature_values
from ..em.monitors import box_dft_batch_bytes
from ..em.materials import loss_is_stepped
from .boundaries3d import AXES
from .definition_fem_design3d import ADJOINT_OBJECTIVE, DESIGN_REGION, EXTRUDE_AXES
from .definition_sources3d import _FLOAT32_FIELDS, face_types, nearest_window_edge, port_cell_counts, window_axes
from .fdtd_adjoint3d import MAX_ORDERS, ModePowerObjective3D, mode_power_result
from .mode_ports3d import MODE_DIRECTIONS

_MODE_SOURCE, _MODE_MONITOR = 'mode_source', 'mode_monitor'
_POINT_RECORDS = ('field_probe', 'resonance_monitor')   # recorded per step, not in the pulses of an optimization
_SPECTRUM_FLOOR = 1e-6           # |S / S(carrier)|^2 below which a wavelength is no longer measured (em.results)
_FILTER_ENTRY_BYTES = 24         # int64 row, int64 column, float64 weight

_FILTER_HELP = ('Radius R of the conic filter rho_tilde_a = sum_b w_ab V_b rho_b / sum_b w_ab V_b, w_ab = max(0, R - '
                '|c_a - c_b|) (V cell volume, c cell centre): smallest feature ~R, no checkerboards; 0 = none. Use >= '
                '2 cells; typical 50-150 nm. Host memory 24 B per filter entry: cells x 4/3 pi (R / dx)^3 entries '
                'free, columns x pi (R / dx)^2 with extrude_axis z.')
_DESIGN_PARAMS = tuple(replace(param, help=_FILTER_HELP) if param.name == 'filter_radius' else param
                       for param in _PLANAR_DESIGN_PARAMS) + (
    Param('extrude_axis', 'choice', 'none', label='Same shape along', choices=EXTRUDE_AXES,
          choice_labels=(('none', 'Nothing (free 3D material)'), ('z', 'z (one etched mask)')),
          help="'z': one density per grid column for all design cells over one another, so the design is one mask "
               'etched straight down, as a lithography step makes; filter_radius is then a planar radius and the '
               "gradient sums over each column. Needed for the study's minimum_width / minimum_gap and for "
               'export_layout(design=...). '
               "'none': one density per cell.",
          tip='z gives the design the same outline at every height, which one etched mask can make; it is needed for '
              'minimum widths and for exporting the design as a mask.'),)
_DESIGN_DESCRIPTION = (
    'Density design region of em_fdtd_3d: every window cell of the selected objects has a density rho in [0, 1], '
    'filtered (conic) and projected (tanh) to rho_bar, and gets eps = eps_min + rho_bar (eps_max - eps_min) in eps_r '
    'and in eps_xx / eps_yy when allocated (isotropic), overwriting the material permittivity. Refused: design cells '
    'that are dispersive, conducting (sigma_e), magnetic (mu_r, sigma_m) or shared by two regions, eps < 1, subpixel '
    'smoothing (the optimization study switches it off itself), polar grids. In an optimization the region must also '
    'keep off the layers of the mode source and of the objective ports (their modes are held fixed by the gradient), '
    'one cell away from perfect conductors and from periodic faces. The design cells have their own entries of the '
    'material index, so an evaluation rewrites those numbers only; the time step does not depend on the design. The '
    'optimization study varies rho to maximise the adjoint_objective sum J; other studies solve the initial_density '
    'design. Output fields design_density = rho_bar (0 outside) and eps_sensitivity (optimization). Result \'xy\' '
    'versus iteration as the 2D design_region: series objective (J, a power fraction) and grayness; extras n_cells, '
    'eps_min, eps_max, mean_density, final_grayness, fill_fraction (volume-weighted mean rho_bar), eta_sensitivity, '
    "note. extrude_axis z: one density per column along z (extra n_variables) and the design's mask as extra layout.")
_DESIGN_SUMMARY = ('Marks the cells whose material a 3D optimization study may change one by one, between two '
                   "permittivities, to improve the 'Optimization objective' features.")

_SHAPE_3D_NOTE = (
    ' em_fdtd_3d: the outline lies in the xy plane and every design cell of a column along z takes the same value (one '
    'etched mask, vertical walls between the lowest and highest cell of the selected objects); refused design cells '
    'and the distances from ports, conductors and periodic faces are those of design_region.')

_OBJECTIVE_PARAMS = (
    Param('quantity', 'choice', 'mode_power', label='Quantity', choices=('mode_power',),
          choice_labels=(('mode_power', 'Mode power through a port'),),
          help="mode_power: fraction T of the source mode's power (nominal power of the one mode_source, exact at its "
               'carrier wavelength) carried by the mode of the mode_monitor named port toward direction; '
               '|S|^2 of that port and wavelength.',
          tip='What this objective measures: the share of the launched power that leaves through one guided mode.'),
    Param('port', 'str', '', label='Port',
          help='Name of the mode_monitor feature of this physics whose mode (mode_number, plane, ranges) is measured.',
          tip='Name of the mode monitor on the output guide.'),
    Param('direction', 'choice', 'positive', label='Direction', choices=MODE_DIRECTIONS,
          choice_labels=(('positive', 'Toward + along the axis'), ('negative', 'Toward - along the axis')),
          help='Travel direction of the counted wave along the monitor normal: positive / negative; use the one out of '
               'the device for a transmission, the one back toward the source for a reflection (weight -1).',
          tip='Which way the counted wave travels through the monitor: normally out of the device.'),
    Param('weight', 'float', 1.0, label='Weight', unit='1',
          help='Factor in J = sum over the enabled objectives and their wavelengths of weight x T (with a target: '
               'weight x -(T - target)^2): 1 maximises, -1 minimises, 0 only records.',
          tip='How much this measurement counts: 1 to increase it, -1 to decrease it, 0 to only record it.'),
    Param('wavelengths', 'float_list', None, label='Design wavelengths', unit='m', min=0.0, min_exclusive=True,
          optional=True,
          help='Vacuum wavelengths [m] at which this objective counts; empty = those of the mode_monitor. Every '
               'wavelength comes from the same pulses, so more of them cost memory and mode solves but no runs; inside '
               f'the spectrum of the source pulse. The gradient is exact up to {MAX_ORDERS} wavelengths per port, for '
               'more it fits the port modes with a small residual (reported above 1 %).',
          tip='Wavelengths at which this goal counts (broadband design); empty uses those of the mode monitor. More '
              'wavelengths hardly take longer.'),
    Param('target', 'float', None, label='Target value', unit='1', min=0.0, max=1.0, optional=True,
          help='Wanted power fraction: each wavelength then adds -weight (T - target)^2 to J, e.g. 0.5 at both outputs '
               'of a 1 x 2 splitter to balance them, 0.1 for a tap. Empty: T itself is maximised.',
          tip='Power share to aim for, from 0 to 1; for example 0.5 at each output of an even splitter. Empty: as much '
              'as possible.'),
)
_OBJECTIVE_DESCRIPTION = (
    'Objective term of the 3D time-domain inverse design (em_fdtd_3d): the fraction T of the launched mode power '
    'arriving in the mode of a mode_monitor, at a list of wavelengths, times weight. The optimization study maximises '
    'J = the sum over every enabled objective. One evaluation is one forward pulse and one adjoint pulse per (port '
    'plane, mode, direction), whatever the number of wavelengths; the gradient dJ/d eps per design cell is shown as '
    'output field eps_sensitivity (dJ/d eps_r per cell volume). It is the gradient of the discrete time-stepping model '
    'up to the ring-down cut off by the study\'s auto_shutoff, the running-spectrum decimation and single precision; '
    'port modes and the source are held fixed. Needs exactly one source in the physics, a mode_source with a gaussian '
    'pulse, and Bloch k = 0. In other studies than optimization (not port_sweep) T is recorded, without a gradient. '
    "Result 'xy' versus vacuum wavelength: series value (T) and weighted (its term of J); extras frequency, "
    'wavelength, quantity, weight, unit, target.')
_OBJECTIVE_SUMMARY = 'Marks a goal for a 3D optimization: the power leaving through a guided mode of a port.'


# ---- readers ----
def _enabled(physics_spec, feature_type) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == feature_type]


def has_design(physics_spec) -> bool:
    """True with an enabled design_region or shape_region on the physics."""
    return any(feature.enabled and feature.type in DESIGN_FEATURE_TYPES for feature in physics_spec.features)


def _objective_ports(context, physics_spec) -> tuple:
    """(number of adjoint runs, number of distinct design wavelengths) of the enabled objectives; unresolved ones count
    nothing (reported by validate). context: a ValidationContext, MemoryContext or TimeContext."""
    monitors = {feature.name: feature for feature in _enabled(physics_spec, _MODE_MONITOR)}
    runs, wavelengths = set(), set()
    for feature in _enabled(physics_spec, ADJOINT_OBJECTIVE):
        values = _feature_values(context, physics_spec, feature)
        if values is None or values['port'] not in monitors:
            continue
        monitor = _feature_values(context, physics_spec, monitors[values['port']])
        if values['weight'] != 0.0:
            runs.add((values['port'], values['direction']))
        if values['wavelengths']:
            wavelengths.update(round(float(value), 15) for value in values['wavelengths'])
        elif monitor is not None:
            wavelengths.update(round(float(value), 15) for value in _monitor_wavelengths(monitor))
    return len(runs), len(wavelengths)


def design_pulse_counts(context) -> tuple:
    """(expected pulses, limit) of an optimization study: per solved design one forward run and one per objective port
    (time estimate)."""
    evaluations, _, limit = optimization_evaluations(context)
    runs = 1 + max(_objective_ports(context, context.physics_spec)[0], 1)
    return evaluations * runs, limit * runs


# ---- design region ----
def _apply_design_region(ctx, solver, feature_spec, values, selection):
    if selection.is_all:   # refused by _validate_design_region
        raise ValueError(f"design_region '{feature_spec.name}' selects 'all': select the design objects")
    return solver.add_design_region([ctx.object_box_mask(name) for name in selection.objects], values['eps_min'],
                                    values['eps_max'], initial_density=values['initial_density'],
                                    filter_radius=values['filter_radius'], projection_beta=values['projection_beta'],
                                    projection_eta=values['projection_eta'],
                                    extruded=values['extrude_axis'] == 'z')


def box_object_cells(vctx, name, axes):
    """Per axis (first, last) window cell with its centre in a 'box' object, None for another kind or an empty one (the
    build then checks the drawn cells)."""
    shape = vctx.shapes.get(name)
    if shape is None or shape.kind != 'box' or axes is None:
        return None
    cells = []
    for axis, (edges, first, last) in zip(AXES, axes):
        low, high = sorted((shape.values[f'{axis}0'], shape.values[f'{axis}1']))
        centres = 0.5 * (edges[:-1] + edges[1:])
        inside = np.flatnonzero((centres >= low) & (centres <= high))
        inside = inside[(inside >= first) & (inside <= last)]
        if not inside.size:
            return None
        cells.append((int(inside[0]), int(inside[-1])))
    return cells


def _port_layers(vctx, physics_spec, axes) -> list:
    """[(feature text, normal axis, its two cell layers, {transverse axis: (first, last) cell of its range})] of the
    mode source and the objectives' monitors."""
    wanted = {values['port'] for feature in _enabled(physics_spec, ADJOINT_OBJECTIVE)
              if (values := _feature_values(vctx, physics_spec, feature)) is not None}
    layers = []
    for feature in _enabled(physics_spec, _MODE_SOURCE) + [monitor for monitor in _enabled(physics_spec, _MODE_MONITOR)
                                                           if monitor.name in wanted]:
        values = _feature_values(vctx, physics_spec, feature)
        if values is None:
            continue
        axis = AXES.index(values['normal'])
        edges, first, last = axes[axis]
        if feature.type == _MODE_SOURCE:
            cell = containing_cell(values['position'], edges, first, last)
            rows = (cell - 1, cell) if values['direction'] == 'positive' else (cell, cell + 1)
        else:
            edge = nearest_window_edge(axes[axis], values['position'])
            rows = (edge - 1, edge)
        ranges = {}
        for other, name in enumerate(AXES):
            limits = values.get(f'range_{name}')
            if other != axis and limits is not None and len(limits) == 2:
                ranges[other] = (nearest_window_edge(axes[other], limits[0]) - 1,
                                 nearest_window_edge(axes[other], limits[1]))
        layers.append((f"{feature.type} '{feature.name}'", axis, rows, ranges))
    return layers


def _placement_issues(vctx, physics_spec, feature_spec, path, names) -> list:
    """Optimization study: a box design object on a port layer (fdtd_adjoint3d checks the drawn cells of every kind)."""
    axes, issues = window_axes(vctx.mesh), []
    if axes is None:
        return issues
    layers = _port_layers(vctx, physics_spec, axes)
    for name in names:
        cells = box_object_cells(vctx, name, axes)
        if cells is None:
            continue
        for text, axis, rows, ranges in layers:
            if any(cells[axis][0] <= row <= cells[axis][1] for row in rows) and all(
                    cells[other][0] <= high and low <= cells[other][1] for other, (low, high) in ranges.items()):
                issues.append(Issue('error', path, f"design object '{name}' reaches the plane of {text}: its mode is "
                                                   'held fixed by the gradient, so keep the design at least one cell '
                                                   f'away along {AXES[axis]}'))
    return issues


def design_object_materials(vctx, names):
    """(name, material, its properties, its dispersion) of the last material drawn on each named object (those without
    one left out)."""
    for name in names:
        owner = None
        for material, properties, dispersion in selected_material_data(vctx.spec):
            try:
                entities = expand_entities(vctx.spec, material.selection)
            except (ValueError, KeyError, TypeError):   # reported at the material
                continue
            if name in entities or 'all' in entities:
                owner = material, properties, dispersion
        if owner is not None:
            yield name, *owner


def _material_issues(vctx, path, names) -> list:
    """The last material drawn on a design object must be lossless (a sigma_e without effect at the time step passes,
    loss_is_stepped), non-magnetic and non-dispersive (the build checks the cells)."""
    issues = []
    dt = getattr(vctx.mesh, 'dt', None)
    for name, material, properties, dispersion in design_object_materials(vctx, names):
        problems = ['dispersion poles'] if dispersion else []
        problems += [f'{key} = {properties[key]}'
                     for key, neutral in (('sigma_e', 0.0), ('mu_r', 1.0), ('sigma_m', 0.0))
                     if isinstance(properties.get(key), (int, float)) and properties[key] != neutral
                     and not (key == 'sigma_e' and dt and not loss_is_stepped(
                         properties[key], plain_number(properties.get('eps_r', 1.0), vctx.parameters) or 1.0, dt))]
        if problems:
            issues.append(Issue('error', path, f"design object '{name}' has the material '{material.name}' with "
                                               f"{', '.join(problems)}: the design sets the permittivity only, so draw "
                                               'it on a lossless, non-magnetic material without dispersion'))
    return issues


def _validate_design_region(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if values['eps_min'] == values['eps_max']:
        issues.append(Issue('warning', path, f"eps_min equals eps_max ({values['eps_min']!r}): the density does not "
                                             'change the permittivity, so there is nothing to optimise'))
    if vctx.study_type != OPTIMIZATION_STUDY:
        issues.append(Issue('info', path, f'design_region keeps its initial_density design in a {vctx.study_type} '
                                          f'study; only an {OPTIMIZATION_STUDY} study changes it'))
    return issues + _cell_issues(vctx, physics_spec, feature_spec, path)


def _cell_issues(vctx, physics_spec, feature_spec, path) -> list:
    """What the cells of a design / shape region must fulfil: drawn objects, a plain material, off the ports (in an
    optimization), no subpixel smoothing."""
    try:
        names = expand_entities(vctx.spec, feature_spec.selection)
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return []
    if 'all' in names:
        return [Issue('error', path, f"{feature_spec.type} selects 'all': select the design objects")]
    issues = _material_issues(vctx, path, names)
    if vctx.study_type == OPTIMIZATION_STUDY:
        return issues + _placement_issues(vctx, physics_spec, feature_spec, path, names)
    if physics_spec.name in subpixel_smoothing_physics(vctx.spec, vctx.registry)[0]:
        issues.append(Issue('error', path, f'a {feature_spec.type} needs subpixel_smoothing off (solver '
                                           'defaults): the averaged face permittivities would not follow the design'))
    return issues


def _validate_shape_region(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    return (validate_shape(vctx, physics_spec, feature_spec, values)
            + _cell_issues(vctx, physics_spec, feature_spec, path))


def _apply_shape_region(ctx, solver, feature_spec, values, selection):
    if selection.is_all:   # refused by _validate_shape_region
        raise ValueError(f"shape_region '{feature_spec.name}' selects 'all': select the design objects")
    outline = shape_outline(ctx.spec.parameters, feature_spec.params, values,
                            model_reach(ctx.domain.physical_extent()))
    return solver.add_shape_region([ctx.object_box_mask(name) for name in selection.objects], outline,
                                   values['eps_min'], values['eps_max'])


def _shape_memory(values, n_selected_cells, mesh, context):
    """As a z-extruded design_region without a filter."""
    return _design_memory({'filter_radius': 0.0, 'extrude_axis': 'z'}, n_selected_cells, mesh, context)


def _design_memory(values, n_selected_cells, mesh, context):
    """Optimization study: the forward and the adjoint E spectra on the design box (complex64) and their sample batches
    on the device; any study: the cell mask, and on the host the filter entries and densities (float64)."""
    cells = max(int(n_selected_cells), 1)
    axes = window_axes(mesh)
    spacing = (math.prod(float(np.median(np.diff(edges))) for edges, _, _ in axes[:2]) if axes else math.inf)
    height = float(np.median(np.diff(axes[2][0]))) if axes else math.inf
    radius = float(values['filter_radius'])
    if values['extrude_axis'] == 'z':
        reached = math.pi * radius ** 2 / spacing
        variables = min(cells, int(mesh.nx) * int(mesh.ny))   # columns: at most every one of the grid
    else:
        reached = 4.0 / 3.0 * math.pi * radius ** 3 / (spacing * height)
        variables = cells
    neighbours = min(float(variables), 1.0 + reached)
    run_items = ()
    if context.spec.study.type == OPTIMIZATION_STUDY:
        n_wavelengths = max(_objective_ports(context, context.physics_spec)[1], 1)
        run_items = (
            (f'design spectra, forward and adjoint (2 x 3 x {n_wavelengths} wavelengths x complex64)',
             2 * 3 * n_wavelengths * COMPLEX64_BYTES * cells),
            ('design sample batches (float32 ring, phases, flush chunk)',
             2 * box_dft_batch_bytes(n_wavelengths, 3 * cells)))
    return MemoryEstimate.from_items(
        (('design cell mask (bool)', BOOL_BYTES * cells),), build_extra=FLOAT32_BYTES * cells, run_items=run_items,
        host_items=((f'design filter entries (~{neighbours:.3g} per density, {_FILTER_ENTRY_BYTES} B each)',
                     int(_FILTER_ENTRY_BYTES * variables * neighbours)),
                    ('design densities, gradients and their totals (12 x float64 per cell)',
                     12 * FLOAT64_BYTES * cells)))


# ---- objective ----
def _apply_objective(ctx, solver, feature_spec, values, selection):
    if ctx.study_type == PORT_SWEEP_STUDY:   # refused by _validate_objective
        raise ValueError(f"adjoint_objective '{feature_spec.name}': a {PORT_SWEEP_STUDY} study has no single source "
                         'the power fraction could refer to; disable the objective')
    return solver.add_objective(ModePowerObjective3D(
        feature_spec.name, values['port'], direction=values['direction'], weight=values['weight'],
        wavelengths=values['wavelengths'] or None, target=values['target']))


def _objective_result(objective, solver) -> dict:
    return mode_power_result(objective, solver.design)


def _validate_objective(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    if vctx.study_type == PORT_SWEEP_STUDY:
        return [Issue('error', path, f'a {PORT_SWEEP_STUDY} study excites every port in turn, so there is no single '
                                     "source this objective's power fraction could refer to: disable it (the S matrix "
                                     'has every transmission)')]
    issues = source_issues(vctx, physics_spec, path)
    monitors = {feature.name: feature for feature in _enabled(physics_spec, _MODE_MONITOR)}
    if values['port'] not in monitors:
        issues.append(Issue('error', path, f"port {values['port']!r} is not an enabled mode_monitor of "
                                           f"'{physics_spec.name}' (mode monitors: {', '.join(monitors) or 'none'})"))
        return issues
    if vctx.study_type == OPTIMIZATION_STUDY and not has_design(physics_spec):
        issues.append(Issue('error', path, f"no enabled design_region or shape_region on '{physics_spec.name}': the "
                                           'objective has no design to change (add one to this physics or disable '
                                           'it)'))
    if values['weight'] == 0.0:
        issues.append(Issue('info', path, 'weight 0: the objective is only recorded'))
    wavelengths = values['wavelengths']
    if not wavelengths:
        monitor = _feature_values(vctx, physics_spec, monitors[values['port']])
        wavelengths = () if monitor is None else _monitor_wavelengths(monitor)
    elif len(set(wavelengths)) != len(wavelengths):
        issues.append(Issue('error', path, 'wavelengths lists a value twice'))
    sources = [_feature_values(vctx, physics_spec, feature) for feature in _enabled(physics_spec, _MODE_SOURCE)]
    if len(sources) == 1 and sources[0] is not None and sources[0]['waveform'] == 'gaussian':
        carrier = C0 / sources[0]['wavelength']
        # |S / S0|^2 = exp(-2 ((f - f0) / (bandwidth f0))^2) of GaussianPulse
        reach = math.sqrt(0.5 * math.log(1.0 / _SPECTRUM_FLOOR)) * sources[0]['bandwidth'] * carrier
        outside = [value for value in wavelengths if abs(C0 / value - carrier) > reach]
        if outside:
            issues.append(Issue('error' if vctx.study_type == OPTIMIZATION_STUDY else 'warning', path,
                                f"wavelength(s) {', '.join(f'{value:.4g}' for value in outside)} m lie outside the "
                                'spectrum of the mode_source pulse: move its wavelength or widen its bandwidth'))
    return issues


def source_issues(vctx, physics_spec, path) -> list:
    """The objectives are fractions of the power of exactly one mode_source with a gaussian pulse."""
    physics_type = vctx.registry.physics_type(physics_spec.type)
    sources = []
    for feature in physics_spec.features:
        try:
            if feature.enabled and physics_type.feature_type(feature.type).category == 'source':
                sources.append(feature)
        except KeyError:   # reported at the feature
            continue
    if len(sources) != 1 or sources[0].type != _MODE_SOURCE:
        found = ', '.join(f"{feature.type} '{feature.name}'" for feature in sources) or 'none'
        return [Issue('error', path, 'the objective is a fraction of the power of one launched mode: the physics needs '
                                     f'exactly one enabled source, a mode_source (found: {found})')]
    values = _feature_values(vctx, physics_spec, sources[0])
    if values is not None and values['waveform'] != 'gaussian':
        return [Issue('error', path, f"mode_source '{sources[0].name}' needs the gaussian waveform: a continuous wave "
                                     'never decays, and has one wavelength only')]
    return []


def _objective_memory(values, n_selected_cells, mesh, context):
    """Optimization study: the adjoint source of the port (float32 re / im planes of 6 samples and up to MAX_ORDERS
    pulse orders, 6 coefficient planes) and, with wavelengths of its own, the spectra and modes of a second monitor."""
    monitors = {feature.name: feature for feature in _enabled(context.physics_spec, _MODE_MONITOR)}
    monitor = (_feature_values(context, context.physics_spec, monitors[values['port']])
               if values['port'] in monitors else None)
    if monitor is None:
        return MemoryEstimate()
    cells = math.prod(port_cell_counts(monitor, mesh))
    n_wavelengths = len(values['wavelengths'] or ()) or int(monitor['n_wavelengths'])
    items = []
    if values['wavelengths']:
        items.append((f"objective port spectra (4 x {n_wavelengths} wavelengths x complex128)",
                      4 * n_wavelengths * COMPLEX128_BYTES * cells))
    orders = min(n_wavelengths, MAX_ORDERS)
    run_items = ((f'adjoint source planes ({orders} pulse orders, float32)',
                  (12 * orders + 6) * FLOAT32_BYTES * cells),) if context.spec.study.type == OPTIMIZATION_STUDY else ()
    return MemoryEstimate.from_items(tuple(items), run_items=run_items, host_items=(
        (f'objective port modes and weights ({n_wavelengths} x 12 complex128 planes)',
         n_wavelengths * 12 * COMPLEX128_BYTES * cells),))


# ---- physics ----
def optimization_issues(vctx, physics_spec, settings_values, path) -> list:
    """What an optimization study cannot do on this physics (fdtd_adjoint3d.DesignAdjoint3D._check_model is the build
    twin)."""
    if vctx.study_type != OPTIMIZATION_STUDY or not vctx.spec.study.solves(physics_spec.name):
        return []
    issues = []
    for present, wanted in ((has_design(physics_spec), 'design_region or shape_region'),
                            (_enabled(physics_spec, ADJOINT_OBJECTIVE), ADJOINT_OBJECTIVE)):
        if not present:
            issues.append(Issue('error', path, f'an optimization study needs an enabled {wanted} on every em_fdtd_3d '
                                               'physics it solves'))
    for other in vctx.spec.physics:
        if other.name != physics_spec.name and has_design(other):
            issues.append(Issue('error', path, f"physics '{other.name}' has a design or shape region too: em_fdtd_3d "
                                               'follows the cells of its own regions only, so optimise one physics '
                                               'at a time (a list of wavelengths in the objectives makes the '
                                               'design broadband)'))
    faces = face_types(physics_spec)
    if any(faces[f'{axis}_lo'] == 'periodic' and settings_values[f'bloch_k{axis}'] != 0.0 for axis in AXES):
        issues.append(Issue('error', path, 'the adjoint gradient needs Bloch k = 0 (the fields of +k and -k are not '
                                           'each other\'s adjoint): set the bloch_k values to 0'))
    if settings_values['track_absorption'] or _q_accum_referenced(vctx.spec, physics_spec.name, vctx.registry):
        issues.append(Issue('error', path, 'absorbed power (track_absorption, q_accum, absorbed_power) has no meaning '
                                           'in an optimization, whose last pulses are adjoint fields: switch it off'))
    if vctx.spec.solver_defaults.conformal_boundaries is True and _enabled(physics_spec, 'pec_domain'):
        issues.append(Issue('error', path, 'conformal_boundaries with a pec_domain: the adjoint gradient does not '
                                           'follow the conformal faces; switch the option off for an optimization'))
    ignored = [feature.name for feature in physics_spec.features if feature.enabled and feature.type in _POINT_RECORDS]
    if ignored:
        issues.append(Issue('warning', path, f"{', '.join(ignored)}: time records are not taken in an optimization "
                                             '(its pulses start over for every design); run a time_dependent study of '
                                             'the finished design for them'))
    return issues


FDTD_DESIGN_FEATURES = (
    FeatureType(DESIGN_REGION, 'Design region', 'domain_condition', 'domain', params=_DESIGN_PARAMS,
                result_kind='xy', description=_DESIGN_DESCRIPTION, summary=_DESIGN_SUMMARY,
                apply=_apply_design_region, result=object_result(design_region_result),
                validate=_validate_design_region, memory_estimate=_design_memory, memory_estimate_context=True,
                precisions=_FLOAT32_FIELDS),
    FeatureType(SHAPE_REGION, 'Shape region', 'domain_condition', 'domain', params=SHAPE_PARAMS, result_kind='xy',
                description=SHAPE_DESCRIPTION + _SHAPE_3D_NOTE, summary=SHAPE_SUMMARY, apply=_apply_shape_region,
                result=object_result(shape_region_result), validate=_validate_shape_region,
                memory_estimate=_shape_memory, memory_estimate_context=True, precisions=_FLOAT32_FIELDS),
    FeatureType(ADJOINT_OBJECTIVE, 'Optimization objective', 'monitor', None, params=_OBJECTIVE_PARAMS,
                result_kind='xy', description=_OBJECTIVE_DESCRIPTION, summary=_OBJECTIVE_SUMMARY,
                apply=_apply_objective,
                result=object_result(_objective_result, with_solver=True),
                validate=_validate_objective, memory_estimate=_objective_memory, memory_estimate_context=True,
                precisions=_FLOAT32_FIELDS),
)
