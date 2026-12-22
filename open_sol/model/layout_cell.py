"""S-parameter models of layout cells (CPU, host numpy, no files, no layout program): an in-memory model.fab_layout
Layout, its ports (LayoutPort: position, outward direction, width, layer) and a process stack made into an em_fdtd_3d
port_sweep model with one mode monitor per port and mode (`cell_model` -> CellModel), and the S matrix of a run of it
referred to the port positions of the layout (`CellModel.sparameters`). io.layout_tools reads the cells of KLayout,
kfactory and gdsfactory into the input; api.layout_cells joins the two and runs."""
# At a port the drawn shapes of every layer the stack uses are cut along the port line (the section just inside the
# port) and drawn on straight, as that section, through the port's side of the window: the absorbing cells outside the
# window repeat its last cells, so the guide runs on through them. The mode monitor lies port_distance outside the
# layout port, its source a few cells further out (physics.em3d.port_sweep3d), the window edge `tail` behind the
# monitor. So everything between the layout port and the window edge is a straight guide, and evanescent fields of the
# device have decayed at the monitor.
# Reference planes: the port sweep refers S to the monitor planes. With beta_i the propagation constant of port i's
# mode (the monitor's n_eff: that of the discrete guide) and d_i the distance from the layout port out to the monitor
# plane the run used (a cell edge), in exp(+j omega t):
#   b_monitor = exp(-j beta d) b_port,  a_port = exp(-j beta d) a_monitor
#   S_port,ij = exp(+j beta_i d_i) S_monitor,ij exp(+j beta_j d_j)
# Port frame of a direction: s = the coordinate along it (growing outward), t = the other one, as drawn (not turned).
import math
import re
from dataclasses import dataclass, replace
from decimal import Decimal

import numpy as np

from ..core.constants import C0
from .expressions import is_identifier
from .fab_layout import Layout, LayoutLayer
from .layout_import import OUTSIDE_NOTE
from .polygon_booleans import boolean, box_ring, loops
from .process_stack import LENGTH_UNITS, _decimal, mask_fills_window, mask_layers, parse_mask, process_stack_model
from .schema import PORT_SWEEP_STUDY
from .spec import DomainSpec, FeatureSpec, MeshSpec, ModelSpec, PhysicsSpec, SolverDefaultsSpec, StudySpec

PHYSICS_NAME, FEATURE_NAME = 'em', 's_matrix'
DEFAULT_MARGIN = 1e-6         # [m] cladding around the shapes
DEFAULT_PORT_MARGIN = 1.5e-6  # [m] port cross-section beside its guide
DEFAULT_POINTS_PER_WAVELENGTH = 15
GRID = 1e-9                   # [m] a port this close to a drawn edge lies on it (twice: the layout's rounding)
PHASE_REFERENCE = ("transverse E of each port's mode at the port position of the layout, for the incoming and the "
                   'outgoing wave (a straight guide of length L: S21 = exp(-j beta L)); read further out in the '
                   "straight guide and moved back by the phase of the port mode's propagation constant")
_FRAMES = {0: ('x', 1.0), 90: ('y', 1.0), 180: ('x', -1.0), 270: ('y', -1.0)}   # direction [deg] -> axis, sign
_ANGLE_TOLERANCE = 1e-6       # [deg]
_MIN_HALF_GAP = 0.1           # of the shortest wavelength: guides closer than twice this have no modes of their own
_TAIL_CELLS, _DISTANCE_CELLS = 6, 3   # uniform mesh: monitor to window edge (source 3 cells out), port to monitor
_PLANE_TEXT = re.compile(r'^([xyz]) = (\S+) m$')   # port_sweep3d.PortSweep3D.planes


@dataclass(frozen=True)
class LayoutPort:
    """A port of a layout cell: name (an identifier), position (x, y) [m] on the end of the drawn guide (the middle of
    its width), direction [deg] pointing out of the device (0 = +x, 90 = +y, 180 = -x, 270 = -y), width [m] of the
    guide (None: the shape drawn at the position), layer = the layout layer the guide is drawn on ('1/0'; None: the
    narrowest shape there among the layers of the stack)."""
    name: str
    position: tuple
    direction: float
    width: float | None = None
    layer: str | None = None


@dataclass(frozen=True)
class CellPort:
    """A port as built, in model coordinates [m]: axis 'x' / 'y', outward 'positive' / 'negative' along it, plane = the
    layout port, monitor = the requested monitor plane (the run takes the nearest cell edge), core = the guide's
    extent across, span = the port cross-section across (None: the whole window), layer, monitors = the mode_monitor
    feature (= S matrix port) of each mode; position = the layout port in layout coordinates."""
    name: str
    axis: str
    outward: str
    plane: float
    monitor: float
    core: tuple
    span: tuple | None
    layer: str
    monitors: tuple
    position: tuple

    @property
    def sign(self) -> float:
        return 1.0 if self.outward == 'positive' else -1.0


@dataclass(frozen=True, eq=False)
class CellModel:
    """The model of a layout cell: spec (a ModelSpec: check, save or run it like any other), ports (CellPort), layers
    (the records of process_stack_model), notes (what was skipped, cut or assumed) and origin = the layout coordinates
    (x, y) [m] of the model's lower corner."""
    spec: ModelSpec
    ports: tuple
    layers: tuple
    notes: tuple
    origin: tuple

    def sparameters(self, results):
        """core.sparameters.SParameters of a run of spec (api Results, live or loaded), phases referred to the port
        positions of the layout (module header). ValueError when the run does not belong to this model."""
        from ..core.sparameters import SParameters

        measured = results.sparameters(PHYSICS_NAME, FEATURE_NAME)
        ports = {monitor: port for port in self.ports for monitor in port.monitors}
        if set(measured.ports) != set(ports):
            raise ValueError(f"the run has the ports {', '.join(measured.ports)}, this layout cell "
                             f"{', '.join(ports)}: it is a run of another model")
        factors = np.empty((measured.frequency.size, measured.n_ports), dtype=np.complex128)
        planes = []
        for index, name in enumerate(measured.ports):
            port, plane = ports[name], _PLANE_TEXT.match(measured.reference_planes[index])
            if plane is None or plane.group(1) != port.axis:
                raise ValueError(f"port '{name}': cannot read the measuring plane "
                                 f'{measured.reference_planes[index]!r} (expected {port.axis} = ... m)')
            distance = port.sign * (float(plane.group(2)) - port.plane)
            asked = port.sign * (port.monitor - port.plane)
            if not 0.0 <= distance <= 2.0 * asked:
                raise ValueError(f"port '{name}' was measured {distance:g} m outside the layout port instead of "
                                 f'{asked:g} m: a run of another model, or cells far too large for this layout')
            beta = _propagation_constant(results.result(PHYSICS_NAME, name), measured.frequency, name)
            factors[:, index] = np.exp(1j * beta * distance)
            planes.append(f'layout port at ({port.position[0]:.6g}, {port.position[1]:.6g}) m, outward '
                          f"{'+' if port.sign > 0.0 else '-'}{port.axis}")
        return SParameters(measured.frequency, factors[:, :, None] * measured.s * factors[:, None, :], measured.ports,
                           measured.modes, tuple(planes), measured.normalization, measured.references,
                           measured.measured, PHASE_REFERENCE, f'layout cell, {measured.source}')


def _propagation_constant(monitor, frequency, name) -> np.ndarray:
    """Complex beta [1/m] of a mode_monitor result at the given frequencies [Hz] (all among the monitor's)."""
    own = np.asarray(monitor['frequency'], dtype=np.float64)
    nearest = np.argmin(np.abs(own[None, :] - frequency[:, None]), axis=1)
    if not np.allclose(own[nearest], frequency, rtol=1e-9, atol=0.0):
        raise ValueError(f"port '{name}': its mode monitor has other frequencies than the S matrix")
    n_eff = (np.asarray(monitor['n_eff'], dtype=np.float64)
             + 1j * np.asarray(monitor['n_eff_imag'], dtype=np.float64))[nearest]
    return 2.0 * math.pi * frequency / C0 * n_eff


def port_pairs(sp, conjugate=False) -> dict:
    """{(port out, port in): complex (f,) array} of an SParameters, S_out,in over sp.frequency (ascending; sp.wavelength
    [m] is the same axis, descending): the plain form circuit scripts take. OpenSol counts phases in exp(+j omega t) (a
    guide: exp(-j beta L)); conjugate=True gives them for tools in exp(-i omega t) (a guide: exp(+i beta L))."""
    s = np.conj(sp.s) if conjugate else sp.s
    return {(out, into): np.array(s[:, i, j]) for i, out in enumerate(sp.ports) for j, into in enumerate(sp.ports)}


# ---- port frames ----
def _direction(port) -> int:
    """0 / 90 / 180 / 270 of a port's direction; ValueError for any other angle."""
    quarter = round(float(port.direction) / 90.0)
    if not math.isfinite(port.direction) or abs(port.direction - 90.0 * quarter) > _ANGLE_TOLERANCE:
        raise ValueError(f"port '{port.name}' points along {port.direction:g} deg: the grid takes ports along x or y "
                         'only (0, 90, 180 or 270 deg); end its guide with a bend to one of them')
    return 90 * (quarter % 4)


def _local(points, direction) -> tuple:
    """(s, t) of (n, 2) points in the frame of a direction."""
    axis, sign = _FRAMES[direction]
    column = 'xy'.index(axis)
    return sign * points[:, column], points[:, 1 - column]


def _box(direction, s0, t0, s1, t1) -> np.ndarray:
    """Ring of the box s0 .. s1, t0 .. t1 of a port frame, in layout coordinates."""
    axis, sign = _FRAMES[direction]
    along = sorted((sign * s0, sign * s1))
    return box_ring(along[0], t0, along[1], t1) if axis == 'x' else box_ring(t0, along[0], t1, along[1])


def port_section(rings, direction, s) -> list:
    """[(t0, t1)] of the region of rings on the line s of a port frame, taken just inside it (the limit from smaller
    s), so a shape that ends at the line still counts: exact vertices, touching intervals joined."""
    ends = []
    for ring in rings:
        along, across = _local(np.asarray(ring, dtype=np.float64), direction)
        next_along, next_across = np.roll(along, -1), np.roll(across, -1)
        rising = along < next_along
        s_lo, t_lo = np.where(rising, along, next_along), np.where(rising, across, next_across)
        s_hi, t_hi = np.where(rising, next_along, along), np.where(rising, next_across, across)
        meets = (s_lo < s) & (s <= s_hi)
        s_lo, t_lo, s_hi, t_hi = s_lo[meets], t_lo[meets], s_hi[meets], t_hi[meets]
        slope = (t_hi - t_lo) / (s_hi - s_lo)
        ends.append(np.column_stack([np.where(s == s_hi, t_hi, t_lo + (s - s_lo) * slope), slope]))
    ends = np.concatenate(ends) if ends else np.zeros((0, 2))
    if len(ends) % 2:
        raise RuntimeError('port section: a drawn region is not closed')
    ends = ends[np.lexsort((-ends[:, 1], ends[:, 0]))]   # just inside, the steeper of two edges meeting here lies lower
    result = []
    for t0, t1 in ends[:, 0].reshape(-1, 2).tolist():
        if t1 <= t0:
            continue
        if result and t0 <= result[-1][1]:
            result[-1] = (result[-1][0], t1)
        else:
            result.append((t0, t1))
    return result


@dataclass(eq=False)
class _Placed:
    """A LayoutPort on its shape: frame direction, s of its line, layer, core interval (t), span limits (t)."""
    port: LayoutPort
    direction: int
    s: float
    layer: str
    core: tuple
    beside: list            # other shapes of its layer on its line
    span: tuple = None


def _placed(port, regions, used, notes) -> _Placed:
    """The port on the shape drawn there; ValueError when there is none on a layer the stack builds."""
    direction = _direction(port)
    position = np.asarray(port.position, dtype=np.float64)
    if position.shape != (2,) or not np.all(np.isfinite(position)):
        raise ValueError(f"port '{port.name}': position must be (x, y) [m], got {port.position!r}")
    width = port.width
    if width is not None and not (math.isfinite(width) and width > 0.0):
        raise ValueError(f"port '{port.name}': width must be > 0 m or None, got {width!r}")
    if port.layer is not None and port.layer not in used:
        raise ValueError(f"port '{port.name}' is on the layout layer '{port.layer}', which no mask of the process "
                         f"stack uses (it uses {', '.join(sorted(used))}): add the layer to the stack, or give the "
                         'layer its guide is drawn on (port_layer)')
    names = sorted(used & set(regions)) if port.layer is None else [port.layer]
    if port.layer is not None and port.layer not in regions:
        raise ValueError(f"port '{port.name}': the layout draws nothing on its layer '{port.layer}'")
    along, across = _local(position[None, :], direction)
    centre, half = float(across[0]), 0.5 * (width or 0.0)
    found = []
    for name in names:
        s = float(along[0])
        edges = np.concatenate([_local(ring, direction)[0] for ring in regions[name]])
        nearest = float(edges[np.argmin(np.abs(edges - s))])
        if abs(nearest - s) <= 2.0 * GRID:
            s = nearest
        intervals = port_section(regions[name], direction, s)
        own = [(t0, t1) for t0, t1 in intervals if t1 > centre - half - GRID and t0 < centre + half + GRID]
        if own:
            core = own[0][0], own[-1][1]
            found.append(_Placed(port, direction, s, name, core, [item for item in intervals if item not in own]))
    if not found:
        shapes = np.concatenate([ring for name in names for ring in regions[name]])
        lower, upper = shapes.min(axis=0), shapes.max(axis=0)
        raise ValueError(
            f"port '{port.name}' at ({position[0]:g}, {position[1]:g}) m, facing {direction} deg, is not on a drawn "
            f"shape of layer {', '.join(names)}: give the end of a guide in metres, the direction pointing out of the "
            f'device (these layers span x {lower[0]:g} .. {upper[0]:g}, y {lower[1]:g} .. {upper[1]:g} m)')
    placed = min(found, key=lambda item: item.core[1] - item.core[0])
    drawn = placed.core[1] - placed.core[0]
    if width is not None and abs(drawn - width) > 2.0 * GRID:
        notes.append(f"port '{port.name}' says {width:g} m wide, the shape of layer {placed.layer} there is {drawn:g} "
                     'm wide: the drawn shape counts')
    return placed


def _set_spans(ports, others, port_margin, wavelength_min, notes) -> None:
    """The cross-section across of every port: its guide and port_margin on both sides, cut in the middle of the gap to
    the next guide; ValueError where that leaves too little."""
    for item in ports:
        neighbours = item.beside + [other.core for other in (*ports, *others)
                                    if other is not item and other.direction == item.direction]
        lower, upper = item.core[0] - port_margin, item.core[1] + port_margin
        for t0, t1 in neighbours:
            if t0 < item.core[1] and t1 > item.core[0]:
                raise ValueError(f"port '{item.port.name}' shares its guide with another port or shape behind it: list "
                                 'every guide end once (several modes of one guide: modes)')
            gap = item.core[0] - t1 if t1 <= item.core[0] else t0 - item.core[1]
            if 0.5 * gap < _MIN_HALF_GAP * wavelength_min:
                raise ValueError(f"port '{item.port.name}': the next guide on its side is only {gap:g} m away, so the "
                                 'two couple and have no modes of their own: lead them apart in the layout (at least '
                                 f'{2.0 * _MIN_HALF_GAP * wavelength_min:g} m, better a micrometre)')
            if t1 <= item.core[0]:
                lower = max(lower, 0.5 * (t1 + item.core[0]))
            else:
                upper = min(upper, 0.5 * (t0 + item.core[1]))
        if lower > item.core[0] - port_margin or upper < item.core[1] + port_margin:
            notes.append(f"port '{item.port.name}': cross-section cut to {item.core[0] - lower:.3g} / "
                         f'{upper - item.core[1]:.3g} m beside its guide, in the middle of the gap to the next one')
        item.span = lower, upper


def _extended(regions, used, placed, spans, edges, overrun) -> dict:
    """The regions of the used layers with the section at every port drawn on straight past the window edge; ValueError
    where another shape stands in front of a port."""
    boxes = {}
    sections = []
    for item, (lower, upper) in zip(placed, spans):
        for name in sorted(used & set(regions)):
            crossing = [(t0, t1) for t0, t1 in port_section(regions[name], item.direction, item.s)
                        if t1 > lower and t0 < upper]
            sections.append((item, name, (lower, upper), crossing))
            boxes.setdefault(name, []).extend(
                [_box(item.direction, item.s, t0, edges[item.direction] + overrun, t1)] for t0, t1 in crossing)
    result = {name: loops(boolean([list(rings), *boxes[name]])) if boxes.get(name) else list(rings)
              for name, rings in regions.items()}
    for item, name, (lower, upper), crossing in sections:
        length = edges[item.direction] - item.s
        band = [_box(item.direction, item.s, lower, edges[item.direction], upper)]
        area = boolean([result[name], band], mode='all').area()
        straight = sum(min(t1, upper) - max(t0, lower) for t0, t1 in crossing) * length
        if abs(area - straight) > 2.0 * GRID * (length + upper - lower):
            raise ValueError(f"port '{item.port.name}': other shapes of layer {name} lie in front of it, between the "
                             'port and the edge of the window (a bend or a guide passing by): the port must be the '
                             'outer end of its guide, with free space ahead')
    return result


# ---- the model ----
def cell_model(layout, ports, stack, wavelength=(1.5e-6, 1.6e-6), n_wavelengths=11, modes=1, absorbed=(),
               port_distance=None, port_margin=DEFAULT_PORT_MARGIN, margin=DEFAULT_MARGIN, window_layers=None,
               mesh=None, points_per_wavelength=DEFAULT_POINTS_PER_WAVELENGTH, subpixel_smoothing=False,
               auto_shutoff=1e-5, max_duration=None, pml_cells=None, unlisted='warn', backend='auto',
               title='Layout cell') -> CellModel:
    """CellModel of a Layout (plane layers) with ports (LayoutPort) and a ProcessStack: an em_fdtd_3d model whose
    port_sweep study gives the complete S matrix. ValueError for whatever does not fit.
    wavelength: (shortest, longest) or one vacuum wavelength [m]; n_wavelengths evenly between them (one: 1). modes:
    guided modes per port, a number or {port name: number}; S port names: '<port>', with several modes
    '<port>_mode<k>' (1 = the largest effective index).
    absorbed: ports whose guide runs out through the window like the others but is not part of S (matched ends).
    port_distance [m]: straight guide from the layout port out to where its waves are read (default: a third of the
    longest wavelength); S refers to the layout port whatever its value. port_margin [m]: cross-section of a port
    beside its guide (cut at the window, and midway to a neighbouring guide).
    margin [m]: space from the shapes to the sides, the top and the bottom of the window: one number, (x, y) or (x, y,
    z). Unless a z value is given, the stack's z_window counts where it has one. The stack's own margin is not used.
    window_layers: the layout layers the window is fitted around (default: all the stack uses); others are cut by it.
    mesh: None = automatic cells, points_per_wavelength in each material; a number = uniform cells [m]; or a MeshSpec.
    subpixel_smoothing, pml_cells, auto_shutoff, max_duration (per port [s], default from the size): as in the model.
    unlisted: layout layers the stack does not name: 'warn' (a note), 'ignore' or 'error'."""
    stack.check()
    notes = []
    ports, absorbed = tuple(ports), tuple(absorbed)
    shortest, longest, n_wavelengths = _band(wavelength, n_wavelengths)
    port_modes = _port_modes(ports, modes)
    margins, z_margin, z_beyond = _margins(margin)
    if not (math.isfinite(port_margin) and port_margin > 0.0):
        raise ValueError(f'port_margin must be > 0 m, got {port_margin!r}')
    mesh_spec, cell = _mesh(mesh, shortest, points_per_wavelength)
    if port_distance is None:
        port_distance = max(longest / 3.0, _DISTANCE_CELLS * cell)
    elif not (math.isfinite(port_distance) and port_distance >= 2.0 * cell and port_distance > 0.0):
        raise ValueError(f'port_distance must be > 0 m and at least two cells, got {port_distance!r}')
    tail = max(0.25 * longest, _TAIL_CELLS * cell)

    solids = [layer.name for layer in layout.layers if layer.triangles is not None]
    if solids:
        raise ValueError(f"layer '{solids[0]}' is a solid: a layout cell has plane layers")
    regions = {layer.name: list(layer.loops) for layer in layout.layers if len(layer.loops)}
    entry_layers = [set() if entry.mask is None else mask_layers(parse_mask(entry.mask)) for entry in stack.layers]
    used = set().union(*entry_layers)
    if not used & set(regions):
        raise ValueError(f"no layer of the process stack is in the layout (stack: {', '.join(sorted(used)) or 'none'}; "
                         f"layout: {', '.join(regions) or 'none'})")

    placed = [_placed(port, regions, used, notes) for port in ports]
    ends = []
    for port in absorbed:
        try:
            ends.append(_placed(port, regions, used, notes))
        except ValueError as exc:
            notes.append(f"port '{port.name}' is left out and its guide ends open in the window, which reflects: {exc}")
    _set_spans(placed, ends, port_margin, shortest, notes)
    port_layers = {item.layer for item in placed}
    window_layers = _window_layers(window_layers, used, regions, port_layers)
    edges = _window_edges(regions, window_layers, [*placed, *ends], port_distance + tail, margins)
    unit = Decimal(LENGTH_UNITS[stack.length_unit])
    walls = max(float(unit) * (abs(entry.bias) + entry.thickness * abs(math.tan(math.radians(entry.sidewall_angle))))
                for entry in stack.layers)
    extended = _extended(regions, used, [*placed, *ends], [item.span or item.core for item in (*placed, *ends)], edges,
                         tail + 2.0 * walls)

    lower, upper = np.array([-edges[180], -edges[270]]), np.array([edges[0], edges[90]])
    size = upper - lower
    z_lo, z_hi = _z_range(stack, entry_layers, window_layers, z_margin, z_beyond, unit)
    spec = ModelSpec(title=title, domain=DomainSpec(size_x=float(size[0]), size_y=float(size[1]),
                                                    size_z=float(z_hi - z_lo)))
    if stack.background is not None:
        background = stack.material_spec(stack.background)
        background.name, background.selection = 'background', ['all']
        spec.materials.append(background)
    layers = tuple(LayoutLayer(name, tuple(rings)) for name, rings in extended.items())
    spec, records, stack_notes = process_stack_model(
        Layout(layers, tuple(layout.notes), solid=False), replace(stack, background=None, margin=None, z_window=None),
        base=spec, offset=(*(-lower), float(-z_lo)), unlisted=unlisted)
    # the extended guides leave the window on purpose
    notes = [note for note in stack_notes if note != OUTSIDE_NOTE] + notes
    notes += _cut_notes(regions, used, lower, upper) + _z_notes(stack, entry_layers, records, port_layers, spec)

    cell_ports = tuple(_cell_port(item, port_modes[item.port.name], port_distance, lower, size) for item in placed)
    band = {'wavelength_start': shortest, 'wavelength_stop': longest, 'n_wavelengths': n_wavelengths}
    spec.physics = [_physics(cell_ports, band, pml_cells)]
    spec.meshes = [mesh_spec]
    if max_duration is None:   # an upper bound only (auto_shutoff ends a pulse): four times across at group index 5
        max_duration = max(2e-12, 20.0 * float(size.sum()) / C0)
    spec.study = StudySpec(type=PORT_SWEEP_STUDY, settings={'auto_shutoff': auto_shutoff,
                                                            'max_duration': float(max_duration)})
    spec.solver_defaults = SolverDefaultsSpec(backend=backend, subpixel_smoothing=bool(subpixel_smoothing))
    spec.description = (
        f"S matrix of a layout cell with the process stack '{stack.title or 'untitled'}': the point (0, 0) of the "
        f'model is ({lower[0]:g}, {lower[1]:g}) m of the layout, stack height z = 0 lies at {float(-z_lo):g} m. Ports '
        f"{', '.join(port.name for port in cell_ports)}; the waves are read {port_distance:g} m outside the layout "
        'ports, in guides drawn on straight.')
    return CellModel(spec, cell_ports, tuple(records), tuple(dict.fromkeys(notes)), tuple(lower.tolist()))


def _band(wavelength, n_wavelengths) -> tuple:
    """(shortest, longest, count) of the wavelength argument."""
    values = [float(value) for value in np.atleast_1d(np.asarray(wavelength, dtype=np.float64))]
    if len(values) not in (1, 2) or not all(math.isfinite(value) and value > 0.0 for value in values) \
            or (len(values) == 2 and not values[0] < values[1]):
        raise ValueError(f'wavelength must be (shortest, longest) or one vacuum wavelength [m], got {wavelength!r}')
    if len(values) == 1:
        return values[0], values[0], 1
    if isinstance(n_wavelengths, bool) or int(n_wavelengths) != n_wavelengths or n_wavelengths < 1:
        raise ValueError(f'n_wavelengths must be a whole number >= 1, got {n_wavelengths!r}')
    return values[0], values[1], int(n_wavelengths)


def _port_modes(ports, modes) -> dict:
    """{port name: number of modes} with the port names checked."""
    if not ports:
        raise ValueError('a layout cell needs at least one port')
    names = [port.name for port in ports]
    for name in names:
        if not is_identifier(name):
            raise ValueError(f'port name {name!r}: letters, digits and _ only, not starting with a digit (ports are '
                             'found by their name in the model and the S matrix): rename the port')
    counts = {name: 1 for name in names} | dict(modes) if isinstance(modes, dict) else dict.fromkeys(names, modes)
    unknown = sorted(set(counts) - set(names))
    if unknown:
        raise ValueError(f"modes: no port {', '.join(map(repr, unknown))}; ports: {', '.join(names)}")
    if any(isinstance(count, bool) or int(count) != count or count < 1 for count in counts.values()):
        raise ValueError(f'modes: whole numbers >= 1 needed, got {modes!r}')
    monitors = [monitor for name in names for monitor in _monitor_names(name, counts[name])]
    if len(set(monitors)) != len(monitors) or FEATURE_NAME in monitors:
        raise ValueError(f"port names must differ from each other and from '{FEATURE_NAME}': {', '.join(monitors)}")
    return {name: int(count) for name, count in counts.items()}


def _monitor_names(name, count) -> tuple:
    return (name,) if count == 1 else tuple(f'{name}_mode{number + 1}' for number in range(int(count)))


def _margins(margin) -> tuple:
    """((x, y), z given or None, z of a stack without a window) [m] of the margin argument."""
    values = np.atleast_1d(np.asarray(margin, dtype=np.float64))
    if values.ndim != 1 or values.size > 3 or not np.all(np.isfinite(values) & (values > 0.0)):
        raise ValueError(f'margin must be > 0 m, one number, (x, y) or (x, y, z), got {margin!r} (a layer that reaches '
                         'far out is cut by leaving it out of window_layers)')
    x, y = (values[0], values[0]) if values.size == 1 else values[:2]
    return ((float(x), float(y)), float(values[2]) if values.size == 3 else None,
            DEFAULT_MARGIN if values.size == 2 else float(values[-1]))


def _mesh(mesh, wavelength_min, points_per_wavelength) -> tuple:
    """(MeshSpec, its cell size [m] where one number sets it, else 0)."""
    if isinstance(mesh, MeshSpec):
        size = mesh.dx if mesh.mode == 'uniform' and isinstance(mesh.dx, (int, float)) else 0.0
        return replace(mesh), float(size)
    if mesh is None:
        return MeshSpec(mode='auto', dx=None, wavelength_min=wavelength_min,
                        points_per_wavelength=points_per_wavelength), 0.0
    size = float(mesh)
    if not (math.isfinite(size) and size > 0.0):
        raise ValueError(f'mesh must be a cell size > 0 m, a MeshSpec or None, got {mesh!r}')
    return MeshSpec(mode='uniform', dx=size), size


def _window_layers(window_layers, used, regions, port_layers) -> set:
    if window_layers is None:
        return used & set(regions)
    chosen = {window_layers} if isinstance(window_layers, str) else set(window_layers)
    unknown = sorted(chosen - used)
    if unknown:
        raise ValueError(f"window_layers: no mask of the process stack uses {', '.join(unknown)}; it uses "
                         f"{', '.join(sorted(used))}")
    return (chosen | port_layers) & set(regions)


def _window_edges(regions, window_layers, placed, reach, margins) -> dict:
    """{direction: s of the window edge on that side}: reach outside the outermost port of the side, and the margin
    around the shapes unless they end at that port."""
    points = np.concatenate([ring for name in sorted(window_layers) for ring in regions[name]])
    edges = {}
    for direction, (axis, _) in _FRAMES.items():
        shapes = float(np.max(_local(points, direction)[0]))
        planes = [item.s for item in placed if item.direction == direction]
        ends = [plane + reach for plane in planes]
        if not planes or shapes > max(planes) + 2.0 * GRID:
            ends.append(shapes + margins['xy'.index(axis)])
        edges[direction] = max(ends)
    return edges


def _shaped(entry) -> bool:
    """Whether a stack entry is a drawn shape, not a film (open where something is drawn or not)."""
    return entry.mask is not None and not mask_fills_window(parse_mask(entry.mask))


def _z_range(stack, entry_layers, window_layers, z_margin, z_beyond, unit) -> tuple:
    """(bottom, top) Decimal [m] of the window in stack heights: the stack's z_window, or the margin around the entries
    drawn with the window's layers (a z margin given, or a stack without a window)."""
    if stack.z_window is not None and z_margin is None:
        return tuple(_decimal(value) * unit for value in stack.z_window)
    drawn = [entry for entry, names in zip(stack.layers, entry_layers) if names & window_layers]
    entries = [entry for entry in drawn if _shaped(entry)] or drawn
    beyond = _decimal(z_beyond if z_margin is None else z_margin)
    return (min(_decimal(entry.z) * unit for entry in entries) - beyond,
            max((_decimal(entry.z) + _decimal(entry.thickness)) * unit for entry in entries) + beyond)


def _cut_notes(regions, used, lower, upper) -> list:
    cut = []
    for name in sorted(used & set(regions)):
        points = np.concatenate(regions[name])
        if np.any(points.min(axis=0) < lower) or np.any(points.max(axis=0) > upper):
            cut.append(name)
    if not cut:
        return []
    return [f"the window cuts the shapes of layer {', '.join(cut)}: they run on into the absorbing cells"]


def _z_notes(stack, entry_layers, records, port_layers, spec) -> list:
    """A note on patterned entries the z window cuts; ValueError when it is one of a port's guides, or none is built."""
    size_z = spec.domain.size_z
    layers_of = {entry.name: names for entry, names in zip(stack.layers, entry_layers)}
    guides = [record for record in records if layers_of[record['layer']] & port_layers]
    if not guides:
        raise ValueError(f"nothing the process stack makes of the port layers {', '.join(sorted(port_layers))} lies in "
                         'the z window: raise z_window, or give a z margin')
    shaped = {entry.name for entry in stack.layers if _shaped(entry)}
    cut = [record['layer'] for record in records if record['layer'] in shaped
           and (record['z0'] < 0.0 or record['z1'] > size_z)]
    if any(record['layer'] in cut for record in guides):
        raise ValueError(f"the z window cuts the guides ({', '.join(cut)}): widen the stack's z_window, or give a z "
                         'margin')
    return [f"the z window cuts the patterned stack layers {', '.join(cut)}"] if cut else []


def _cell_port(item, count, port_distance, lower, size) -> CellPort:
    axis, sign = _FRAMES[item.direction]
    along, across = 'xy'.index(axis), 1 - 'xy'.index(axis)
    plane = sign * item.s - lower[along]
    core = tuple(float(value - lower[across]) for value in item.core)
    span = (max(float(item.span[0] - lower[across]), 0.0),
            min(float(item.span[1] - lower[across]), float(size[across])))
    if span[0] <= 0.0 and span[1] >= size[across]:
        span = None
    return CellPort(item.port.name, axis, 'positive' if sign > 0.0 else 'negative', float(plane),
                    float(plane + sign * port_distance), core, span, item.layer, _monitor_names(item.port.name, count),
                    tuple(float(value) for value in item.port.position))


def _physics(ports, band, pml_cells) -> PhysicsSpec:
    """em_fdtd_3d with the port sweep feature and one mode monitor per port and mode."""
    # a pulse centred in frequency; at the ends of the band its field spectrum is still at least exp(-1/4) of the peak
    f_lo, f_hi = C0 / band['wavelength_stop'], C0 / band['wavelength_start']
    centre = 0.5 * (f_lo + f_hi)
    features = [FeatureSpec(FEATURE_NAME, 'sparameters', [], {
        'ports': ', '.join(f'{monitor}:{port.outward}' for port in ports for monitor in port.monitors),
        'wavelength': C0 / centre, 'bandwidth': max(0.1, (f_hi - f_lo) / centre),
        'export': False})]   # its file would refer to the monitor planes, not to the layout ports
    for port in ports:
        across = 'y' if port.axis == 'x' else 'x'
        limits = {} if port.span is None else {f'range_{across}': list(port.span)}
        features += [FeatureSpec(monitor, 'mode_monitor', [], {'normal': port.axis, 'position': port.monitor,
                                                               'mode_number': number, **limits, **band})
                     for number, monitor in enumerate(port.monitors, start=1)]
    return PhysicsSpec(PHYSICS_NAME, 'em_fdtd_3d', settings={} if pml_cells is None else {'pml_cells': int(pml_cells)},
                       features=features)
