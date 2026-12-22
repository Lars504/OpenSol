"""Self-tests of layout cells made into S-parameter models: the adapter and the built 3D models on stand-in cells (no
layout program needed), the reference shift on synthetic waves, cells of klayout and gdsfactory where installed, and one
small FDTD run of a straight cell."""
import math
from types import SimpleNamespace

import numpy as np

from ..core.constants import C0
from .schema import PORT_SWEEP_STUDY, SelfTestCase
from .selftest_helpers import SubChecks, raises
from .selftests_process_stack import _material_at, _section_box

_NM, _UM = 1e-9, 1e-6
_ROUND = 1e-12                # [m] float64 sums of a 10 um layout (uncalibrated; round-off is ~1e-21)
_WAVELENGTH = (1.5e-6, 1.6e-6)
_REACH = 1.6e-6 / 3.0 + 0.25 * 1.6e-6   # [m] layout port to window edge: port_distance + tail defaults
_SPEC_EPS = 12.0

# ---- small run: core 0.3 (y) x 0.2 um (z) along x in vacuum, window 26 x 26 x 24 cells + 8 per face ----
_CELL = 50e-9                 # m
_LENGTH, _PORT_DISTANCE = 0.4e-6, 0.15e-6   # m
_RUN_BAND = (0.97e-6, 1.03e-6)
# estimated, not calibrated: the port modes are those of the discrete guide, so the tolerances of the straight guide of
# em3d_port_sweep hold (CPML ~1e-3 of the amplitude, ring-down left at auto_shutoff 1e-6 ~1e-3)
_TRANSMISSION_TOLERANCE = 0.01   # ||S21| - 1|
_PHASE_TOLERANCE = 0.02          # rad of -beta L (~5 rad)
_REFLECTION_BOUND = 0.02         # |S11|, |S22|


def _stack(**changes):
    """Core of eps 12, 0.22 um high on layer 1/0, in a cladding of eps 2.1."""
    from .process_stack import ProcessStack, StackLayer

    core = {key: changes.pop(key) for key in ('mask', 'z', 'thickness') if key in changes}
    entry = {'mask': '1/0', 'z': 0.0, 'thickness': 0.22, **core}
    data = {'length_unit': 'um', 'layers': [StackLayer(name='core', material='guide', **entry)],
            'materials': {'guide': {'properties': {'eps_r': _SPEC_EPS}}, 'clad': {'properties': {'eps_r': 2.1}}},
            'background': 'clad', 'title': 'Self-test process'}
    return ProcessStack(**{**data, **changes})


# ---- stand-ins for klayout and gdsfactory objects ----
class _Region:
    """What io.layout_tools uses of klayout.db.Region, for shapes that do not overlap."""

    def __init__(self, shapes):
        self.shapes = list(shapes)

    def __add__(self, other):
        return _Region(self.shapes + other.shapes)

    def merge(self):
        return self

    def each(self):
        return iter(self.shapes)


def _polygon(hull, *holes):
    points = [[SimpleNamespace(x=x, y=y) for x, y in ring] for ring in (hull, *holes)]
    return SimpleNamespace(each_point_hull=lambda: iter(points[0]), holes=lambda: len(points) - 1,
                           each_point_hole=lambda index: iter(points[index + 1]))


def _box(x0, y0, x1, y1):
    """Corners clockwise, as klayout gives a hull."""
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


def _info(layer, datatype, name=''):
    return SimpleNamespace(layer=layer, datatype=datatype, name=name)


def _tool_port(name, x, y, orientation, port_type='optical', info=None):
    """A port as kfactory / gdsfactory give it (micrometres)."""
    return SimpleNamespace(name=name, dcenter=(x, y), orientation=orientation, dwidth=0.5,
                           layer_info=info or _info(1, 0), port_type=port_type)


def _fake_cell(shapes, ports=()):
    """shapes [(LayerInfo, [polygon, ...])] on a 1 nm grid."""
    database = SimpleNamespace(dbu=0.001, layer_indexes=lambda: list(range(len(shapes))),
                               get_info=lambda index: shapes[index][0])
    return SimpleNamespace(name='device', layout=lambda: database, ports=list(ports),
                           begin_shapes_rec=lambda index: shapes[index][1])


def _bend_cell():
    """An L of two boxes, in at the left (o1), out at the top (o2); a frame on 9/0 and on a layer with a name only."""
    frame = _polygon(_box(0, 1000, 2000, 2000), _box(500, 1250, 1500, 1750))
    return _fake_cell([(_info(1, 0), [_polygon(_box(0, -250, 3000, 250))]),
                       (_info(9, 0), [frame]),
                       (_info(1, 0), [_polygon(_box(2500, 250, 3000, 3000))]),
                       (_info(-1, -1, 'marker'), [_polygon(_box(0, 0, 100, 100))]),
                       (_info(4, 0), [])],
                      [_tool_port('o1', 0.0, 0.0, 180.0), _tool_port('o2', 2.75, 3.0, 90.0),
                       _tool_port('e1', 1.0, 2.0, 90.0, 'electrical', _info(9, 0))])


def _boxes_layout(*boxes, layer='1/0'):
    """Layout of boxes [um] on one layer."""
    from .fab_layout import Layout, LayoutLayer
    from .polygon_booleans import boolean, box_ring, loops

    rings = loops(boolean([[box_ring(*(value * _UM for value in box))] for box in boxes]))
    return Layout((LayoutLayer(layer, tuple(rings)),), (), solid=False)


def _close(values, expected):
    return bool(np.allclose(values, expected, rtol=0.0, atol=_ROUND))


def _features(model):
    return {feature.name: feature for feature in model.spec.physics[0].features}


# ---- data checks ----
def _adapter_checks(checks):
    from ..io.layout_tools import _chosen_ports, cell_layout, read_cell
    from .polygon_booleans import rings_area

    cell = _bend_cell()
    layout = cell_layout(cell, _Region)
    regions = {layer.name: layer.loops for layer in layout.layers}
    checks.add('layers', list(regions) == ['1/0', '9/0', 'marker'], list(regions))
    checks.add_relative('merged_area', rings_area(regions['1/0']), (3.0 * 0.5 + 2.75 * 0.5) * _UM ** 2, 1e-9)
    checks.add('one_shape', len(regions['1/0']) == 1 and len(regions['9/0']) == 2)
    checks.add_relative('hole_area', rings_area(regions['9/0']), 1.5 * _UM ** 2, 1e-9)
    ports, absorbed = _chosen_ports(cell.ports, None, 'optical')
    checks.add('ports', [port.name for port in ports] == ['o1', 'o2'] and not absorbed
               and [port.direction for port in ports] == [180.0, 90.0] and ports[1].layer == '1/0'
               and _close(ports[1].position, (2.75 * _UM, 3.0 * _UM)) and _close(ports[1].width, 0.5 * _UM))
    chosen, absorbed = _chosen_ports(cell.ports, ['o2'], 'optical')
    checks.add('port_subset', [port.name for port in chosen] == ['o2'] and [port.name for port in absorbed] == ['o1'])
    table = {'name': 'a', 'position': (0.0, 0.0), 'direction': 180.0}
    _, chosen, _ = read_cell(layout, ports=table, port_layer='1/0')
    checks.add('port_table', len(chosen) == 1 and chosen[0].name == 'a' and chosen[0].layer == '1/0')
    checks.add_raises('no_ports', lambda: read_cell(layout))
    checks.add_raises('no_such_port', lambda: _chosen_ports(cell.ports, ['o9'], 'optical'))
    checks.add_raises('no_such_type', lambda: _chosen_ports(cell.ports, None, 'fibre'))
    checks.add_raises('wrong_key', lambda: read_cell(layout, ports=[{**table, 'orientation': 180.0}]))
    checks.add_raises('no_cell', lambda: read_cell(3.0), TypeError)
    checks.add_raises('no_shapes', lambda: cell_layout(_fake_cell([]), _Region))
    return layout, ports


def _bend_checks(checks, layout, ports):
    """The L: window, planes, spans, the guides run out through the window, the features."""
    from .layout_cell import cell_model

    model = cell_model(layout, ports, _stack(), wavelength=_WAVELENGTH, n_wavelengths=3, modes={'o1': 2})
    domain, (first, second) = model.spec.domain, model.ports
    size = _REACH + 4.0 * _UM, 4.25 * _UM + _REACH, 2.22 * _UM
    checks.add('window', _close((domain.size_x, domain.size_y, domain.size_z), size),
               [domain.size_x, domain.size_y, domain.size_z])
    checks.add('origin', _close(model.origin, (-_REACH, -1.25 * _UM)), list(model.origin))
    distance = 1.6 * _UM / 3.0
    checks.add('port_x', (first.axis, first.outward) == ('x', 'negative')
               and _close((first.plane, first.monitor), (_REACH, _REACH - distance))
               and _close(first.core, (1.0 * _UM, 1.5 * _UM)) and _close(first.span, (0.0, 3.0 * _UM)))
    checks.add('port_y', (second.axis, second.outward) == ('y', 'positive')
               and _close((second.plane, second.monitor), (4.25 * _UM, 4.25 * _UM + distance))
               and _close(second.core, (_REACH + 2.5 * _UM, _REACH + 3.0 * _UM))
               and _close(second.span, (_REACH + 1.0 * _UM, size[0])))
    middle, step = 1.11 * _UM, 10.0 * _NM
    places = [(step, 1.25 * _UM, middle), (second.core[0] + 0.25 * _UM, size[1] - step, middle),
              (second.core[0] + 0.25 * _UM, 2.0 * _UM, middle), (step, 1.75 * _UM, middle),
              (size[0] - step, 1.25 * _UM, middle), (step, 1.25 * _UM, 1.23 * _UM)]
    found = _material_at(model.spec, places)
    checks.add('extended', found == ['guide'] * 3 + ['background'] * 3, found)
    outline = _section_box(model.spec, 'core_1', middle)
    checks.add('past_the_window', outline[0] < -0.1 * _UM and outline[3] > size[1] + 0.1 * _UM, outline.tolist())
    features = _features(model)
    sweep, high = features['s_matrix'].params, features['o1_mode2'].params
    checks.add('features', sweep['ports'] == 'o1_mode1:negative, o1_mode2:negative, o2:positive'
               and (high['normal'], high['mode_number']) == ('x', 2) and high['position'] == first.monitor
               and high['range_y'] == list(first.span) and features['o2'].params['range_x'] == list(second.span)
               and (high['wavelength_start'], high['wavelength_stop'], high['n_wavelengths']) == (*_WAVELENGTH, 3),
               sweep['ports'])
    checks.add('study', model.spec.study.type == PORT_SWEEP_STUDY and model.spec.meshes[0].mode == 'auto'
               and model.spec.meshes[0].wavelength_min == _WAVELENGTH[0])
    checks.add('unlisted_note', any('9/0' in note for note in model.notes), list(model.notes))


def _pair_checks(checks):
    """Two parallel guides: cross-sections cut midway, ends absorbed or refused."""
    from .layout_cell import LayoutPort, cell_model

    def pair(gap):
        centre = 0.5 * (0.5 + gap)
        layout = _boxes_layout((0.0, -centre - 0.25, 4.0, -centre + 0.25), (0.0, centre - 0.25, 4.0, centre + 0.25))
        return layout, [LayoutPort(name, (x * _UM, sign * centre * _UM), direction, layer='1/0')
                        for name, x, sign, direction in (('a', 0.0, -1.0, 180.0), ('b', 0.0, 1.0, 180.0),
                                                         ('c', 4.0, -1.0, 0.0), ('d', 4.0, 1.0, 360.0))]

    layout, ports = pair(0.7)
    model = cell_model(layout, ports, _stack(), wavelength=_WAVELENGTH)
    spans = [port.span for port in model.ports]
    checks.add('spans_midway', _close(spans, [(0.0, 1.85 * _UM), (1.85 * _UM, 3.7 * _UM)] * 2)
               and any('cross-section cut' in note for note in model.notes), spans)
    checks.add('full_turn', model.ports[3].outward == 'positive')
    part = cell_model(layout, ports[:3], _stack(), wavelength=_WAVELENGTH, absorbed=ports[3:])
    place = (part.spec.domain.size_x - 10.0 * _NM, 2.45 * _UM, 1.11 * _UM)
    checks.add('absorbed_end', len(part.ports) == 3 and 'd' not in _features(part)
               and _material_at(part.spec, [place]) == ['guide'] and _close(part.ports[2].span[1], 1.85 * _UM))
    checks.add_raises('coupled_ports', lambda: cell_model(*pair(0.2), _stack(), wavelength=_WAVELENGTH))


def _refusal_checks(checks):
    from .layout_cell import LayoutPort, cell_model

    guide = _boxes_layout((0.0, -0.25, 3.0, 0.25))
    ends = [LayoutPort('west', (0.0, 0.0), 180.0), LayoutPort('east', (3.0 * _UM, 0.0), 0.0)]

    def refused(name, layout=guide, ports=ends, stack=None, **options):
        checks.add_raises(name, lambda: cell_model(layout, ports, stack or _stack(), **options))

    model = cell_model(guide, ends, _stack(), wavelength=1.55e-6)
    checks.add('one_wavelength', _features(model)['west'].params['n_wavelengths'] == 1)
    refused('no_port', ports=[])
    refused('oblique', ports=[LayoutPort('west', (0.0, 0.0), 135.0)])
    refused('beside_the_guide', ports=[LayoutPort('west', (0.0, 1.0 * _UM), 180.0)])
    refused('micrometres', ports=[LayoutPort('east', (3.0, 0.0), 0.0)])
    refused('inside_out', ports=[LayoutPort('west', (0.0, 0.0), 0.0)])
    refused('layer_not_in_stack', ports=[LayoutPort('west', (0.0, 0.0), 180.0, layer='7/0')])
    refused('stack_without_layer', stack=_stack(mask='2/0'))
    refused('no_identifier', ports=[LayoutPort('o-1', (0.0, 0.0), 180.0)])
    refused('same_name', ports=[ends[0], ends[0]])
    refused('same_end_twice', ports=[ends[0], LayoutPort('again', (0.0, 0.0), 180.0)])
    refused('shape_in_front', layout=_boxes_layout((0.0, -0.25, 3.0, 0.25), (-0.6, -0.4, -0.4, 0.4)))
    refused('no_margin', margin=0.0)
    refused('unknown_window_layer', window_layers=['8/0'])
    refused('guide_cut_in_z', stack=_stack(z_window=[-1.0, 0.1]))
    refused('band', wavelength=(1.6e-6, 1.5e-6))
    refused('modes', modes={'north': 2})
    refused('unlisted', stack=_stack(ignore_layers=[]), layout=_two_layers(guide), unlisted='error')


def _two_layers(layout):
    from .fab_layout import Layout, LayoutLayer

    return Layout((*layout.layers, LayoutLayer('5/0', layout.layers[0].loops)), (), solid=False)


def _synthetic_results(model, true_s, frequency, betas, planes):
    """What CellModel.sparameters reads of a run: waves measured at planes, the monitors' results on descending
    frequencies."""
    from ..core.sparameters import SParameters

    distance = np.array([port.sign * (plane - port.plane) for port, plane in zip(model.ports, planes)])
    decay = np.exp(-1j * betas * distance)
    names = tuple(port.name for port in model.ports)
    measured = SParameters(frequency, decay[:, :, None] * true_s * decay[:, None, :], names,
                           reference_planes=tuple(f'{port.axis} = {plane!r} m'
                                                  for port, plane in zip(model.ports, planes)))
    index = (betas * C0 / (2.0 * math.pi * frequency[:, None]))[::-1]
    monitors = {name: {'frequency': frequency[::-1], 'n_eff': index[:, i].real, 'n_eff_imag': index[:, i].imag}
                for i, name in enumerate(names)}
    return SimpleNamespace(sparameters=lambda physics, feature: measured,
                           result=lambda physics, feature: monitors[feature])


def _shift_checks(checks, layout, ports):
    from .layout_cell import cell_model, port_pairs

    model = cell_model(layout, ports, _stack(), wavelength=_WAVELENGTH, n_wavelengths=4)
    rng = np.random.default_rng(3)
    true_s = rng.normal(size=(4, 2, 2)) + 1j * rng.normal(size=(4, 2, 2))
    frequency = np.linspace(C0 / _WAVELENGTH[1], C0 / _WAVELENGTH[0], 4)
    betas = 2.0 * math.pi * frequency[:, None] / C0 * (np.array([2.4, 1.9 - 1e-3j]) + 0.1 * np.arange(4)[:, None])
    # the planes a run uses are cell edges near those asked for
    planes = [port.monitor + 7.0 * _NM for port in model.ports]
    sp = model.sparameters(_synthetic_results(model, true_s, frequency, betas, planes))
    checks.add_error('reference_shift', np.max(np.abs(sp.s - true_s)), 1e-11)
    checks.add('reference_text', all('layout port' in text for text in sp.reference_planes), sp.reference_planes[0])
    pairs, conjugate = port_pairs(sp), port_pairs(sp, conjugate=True)
    checks.add('pairs', set(pairs) == {(a, b) for a in ('o1', 'o2') for b in ('o1', 'o2')}
               and np.array_equal(pairs['o2', 'o1'], sp.s[:, 1, 0])
               and np.array_equal(conjugate['o1', 'o2'], np.conj(sp.s[:, 0, 1])))
    far = [port.monitor + port.sign * 2.0 * _UM for port in model.ports]
    checks.add_raises('plane_of_another_run', lambda: model.sparameters(
        _synthetic_results(model, true_s, frequency, betas, far)))
    renamed = cell_model(layout, ports[:1], _stack(), wavelength=_WAVELENGTH, absorbed=ports[1:])
    checks.add_raises('other_ports', lambda: renamed.sparameters(
        _synthetic_results(model, true_s, frequency, betas, planes)))


def _section_checks(checks):
    """The section on a line through vertices, slanted sides and a hole, taken just inside the line."""
    from .layout_cell import port_section
    from .polygon_booleans import box_ring

    trapezium = np.array([(0.0, 0.0), (2.0, 1.0), (2.0, 3.0), (0.0, 4.0)])
    checks.add('section_end', port_section([trapezium], 0, 2.0) == [(1.0, 3.0)])
    checks.add('section_slanted', port_section([trapezium], 0, 1.0) == [(0.5, 3.5)])
    checks.add('section_other_side', port_section([trapezium], 180, 0.0) == [(0.0, 4.0)])
    checks.add('section_outside', port_section([trapezium], 0, 2.5) == [])
    frame = [box_ring(0.0, 0.0, 4.0, 4.0), box_ring(1.0, 1.0, 3.0, 3.0)[::-1]]
    checks.add('section_hole', port_section(frame, 90, 2.0) == [(0.0, 1.0), (3.0, 4.0)])


def _check_model(_results):
    checks = SubChecks()
    layout, ports = _adapter_checks(checks)
    _section_checks(checks)
    _bend_checks(checks, layout, ports)
    _pair_checks(checks)
    _refusal_checks(checks)
    _shift_checks(checks, layout, ports)
    return checks.result()


# ---- cells of installed layout programs ----
def _klayout_checks(checks):
    try:
        import klayout.db as kdb
    except ImportError:
        checks.add('klayout', True, 'skipped: klayout is not installed')
        return
    from ..io.layout_tools import read_cell
    from .layout_cell import cell_model
    from .polygon_booleans import rings_area

    database = kdb.Layout()
    layer = database.layer(1, 0)
    arm, device = database.create_cell('arm'), database.create_cell('device')
    arm.shapes(layer).insert(kdb.Path([kdb.Point(0, 0), kdb.Point(3000, 0)], 500))
    arm.shapes(layer).insert(kdb.Text('note', kdb.Trans(0, 0)))
    device.insert(kdb.CellInstArray(arm.cell_index(), kdb.Trans(1, False, 0, 0)))   # turned by 90 deg
    device.shapes(layer).insert(kdb.Box(-250, 2000, 250, 4000))
    table = [{'name': 'south', 'position': (0.0, 0.0), 'direction': 270.0},
             {'name': 'north', 'position': (0.0, 4.0 * _UM), 'direction': 90.0, 'width': 0.5 * _UM, 'layer': '1/0'}]
    layout, ports, _ = read_cell(database, ports=table)
    checks.add('klayout_layers', [item.name for item in layout.layers] == ['1/0'])
    checks.add_relative('klayout_area', rings_area(layout.layers[0].loops), 2.0 * _UM ** 2, 1e-9)
    model = cell_model(layout, ports, _stack(), wavelength=_WAVELENGTH)
    checks.add('klayout_ports', [port.outward for port in model.ports] == ['negative', 'positive']
               and _close([port.plane for port in model.ports], (_REACH, _REACH + 4.0 * _UM)))
    checks.add('klayout_cell', rings_area(read_cell(device, ports=table)[0].layers[0].loops)
               == rings_area(layout.layers[0].loops))
    checks.add_raises('klayout_no_ports', lambda: read_cell(device))
    database.create_cell('other')
    checks.add('klayout_top_cells', raises(lambda: read_cell(database, ports=table))
               and len(read_cell(database, ports=table, top_cell='device')[1]) == 2)


def _gdsfactory_checks(checks):
    try:
        import gdsfactory as gf
    except ImportError:
        checks.add('gdsfactory', True, 'skipped: gdsfactory is not installed')
        return
    from ..io.layout_tools import read_cell
    from .layout_cell import cell_model

    try:
        gf.get_active_pdk()
    except ValueError:   # none chosen yet: its generic one knows the layer 1/0
        gf.gpdk.PDK.activate()
    component = gf.Component()
    component.add_polygon([(0.0, -0.25), (3.0, -0.25), (3.0, 0.25), (0.0, 0.25)], layer=(1, 0))
    component.add_port(name='o1', center=(0.0, 0.0), width=0.5, orientation=180, layer=(1, 0))
    component.add_port(name='o2', center=(3.0, 0.0), width=0.5, orientation=0, layer=(1, 0))
    layout, ports, absorbed = read_cell(component)
    model = cell_model(layout, ports, _stack(), wavelength=_WAVELENGTH)
    checks.add('gdsfactory_ports', [port.name for port in model.ports] == ['o1', 'o2'] and not absorbed
               and [port.layer for port in ports] == ['1/0', '1/0']
               and _close([port.plane for port in model.ports], (_REACH, _REACH + 3.0 * _UM)),
               [port.name for port in ports])
    checks.add('gdsfactory_subset', [port.name for port in read_cell(component, ports=['o2'])[2]] == ['o1'])


def _check_tools(_results):
    checks = SubChecks()
    _klayout_checks(checks)
    _gdsfactory_checks(checks)
    return checks.result()


# ---- small run ----
def _straight_model():
    from .layout_cell import LayoutPort, cell_model

    length = _LENGTH / _UM
    return cell_model(
        _boxes_layout((0.0, -0.15, length, 0.15)),
        [LayoutPort('west', (0.0, 0.0), 180.0), LayoutPort('east', (_LENGTH, 0.0), 0.0)],
        _stack(z=0.0, thickness=0.2, background=None), wavelength=_RUN_BAND, n_wavelengths=3,
        port_distance=_PORT_DISTANCE, margin=0.5e-6, mesh=_CELL, pml_cells=8, auto_shutoff=1e-6, max_duration=4e-13,
        backend='cpu', title='Self-test: S matrix of a straight layout cell')


def _check_run(results_by_name):
    """|S21| = 1 and arg S21 = -beta L between the layout ports, beta that of the ports' discrete mode."""
    results, model = results_by_name['run'], _straight_model()
    checks = SubChecks()
    sp = model.sparameters(results)
    checks.add('ports', sp.complete and set(sp.ports) == {'west', 'east'} and sp.frequency.size == 3)
    west, east = sp.port_index('west'), sp.port_index('east')
    monitor = results.result('em', 'west')
    order = np.argsort(np.asarray(monitor['frequency']))
    beta = 2.0 * math.pi * sp.frequency / C0 * np.asarray(monitor['n_eff'])[order]
    s21 = sp.s[:, east, west]
    phase_error = np.angle(s21 / np.exp(-1j * beta * _LENGTH))
    checks.add_error('transmission', np.max(np.abs(np.abs(s21) - 1.0)), _TRANSMISSION_TOLERANCE)
    checks.add_error('phase', np.max(np.abs(phase_error)), _PHASE_TOLERANCE)
    checks.add_bound('reflection', np.max(np.abs(sp.s[:, [west, east], [west, east]])), _REFLECTION_BOUND)
    return checks.result(s21=np.abs(s21).tolist(), phase_error=phase_error.tolist())


LAYOUT_CELL_SELFTEST_CASES = (
    SelfTestCase(
        name='layout_cell_model',
        label='Layout cells: ports, window and S matrix reference of the built 3D model',
        description=(
            'CPU, no run, no layout program: stand-ins for the cell and port objects of klayout / gdsfactory are read '
            '(layers merged, a hole kept, optical ports chosen). An L-shaped guide with an x and a y port: window, '
            'port and monitor planes and cross-sections against the closed forms (1e-12 m), the guides drawn on past '
            'the window edge, the monitors and the port sweep. Two guides 0.7 um apart: cross-sections cut midway, an '
            'absorbed end; 0.2 um apart refused. The refusals: oblique, misplaced, repeated or badly named ports, a '
            'layer the stack lacks, a shape in front of a port, a guide cut by the z window. The shift of S from '
            'the monitor planes to the layout ports recovers a random S from synthetic waves (1e-11). error = failed '
            'sub-checks, tolerance 0.'),
        specs=lambda: {},
        check=_check_model,
        max_wall_time=30.0),
    SelfTestCase(
        name='layout_cell_tools',
        label='Layout cells: real klayout and gdsfactory cells read in memory',
        description=(
            'CPU, no run; each part passes as skipped where its package is not installed. klayout: a path in a turned '
            'instance and a box overlapping it are one 2 um2 shape, its text ignored, ports from a table; two top '
            'cells need a name. gdsfactory: a component with two ports gives the model its ports by name, a chosen '
            'port leaves the other absorbed. error = failed sub-checks, tolerance 0.'),
        specs=lambda: {},
        check=_check_tools,
        max_wall_time=60.0),
    SelfTestCase(
        name='layout_cell_straight_guide',
        label='Layout cells: S matrix of a straight cell from FDTD',
        description=(
            'A 0.4 um long, 0.3 x 0.2 um core of eps 12 in vacuum as a layout cell with a process stack, 50 nm cells, '
            'read 0.15 um outside each port: |S21| = 1 within 0.01, arg S21 = -beta L between the layout ports within '
            "0.02 rad (beta of the ports' discrete mode), |S11| and |S22| below 0.02. Tolerances estimated from the "
            'absorbing cells and the ring-down left. error = failed sub-checks, tolerance 0.'),
        specs=lambda: {'run': _straight_model().spec},
        check=_check_run,
        max_wall_time=120.0),
)
