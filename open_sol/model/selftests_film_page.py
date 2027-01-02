"""Self-tests of the helium film page (viz.film_viewer), of the page of curves and tables (viz.curve_viewer) and of the
page of a run (viz.run_page) round one: the written page holds the given numbers, large data is thinned and says so,
wrong settings are refused; units of derived values. Made-up data, no model run, no picture."""
import base64
import dataclasses
import json
import re
import tempfile
from pathlib import Path

import numpy as np

from .schema import SelfTestCase
from .selftest_helpers import SubChecks


def _check_page(_results):
    from ..core.constants import K_B
    from ..viz import film_viewer
    from ..viz.film_scene import (FilmCorner, FilmMovingFlow, FilmScene, FilmTrap, FilmVortexEnergy, FilmVortexSignal,
                                  synthetic_disk, synthetic_sphere)
    checks = SubChecks()

    def decoded(text, dtype):
        return np.frombuffer(base64.b64decode(text), dtype=dtype)

    def refused(name, words, **figure):
        try:
            film_viewer.film_page_data(scene, figure=figure)
        except ValueError as exc:
            checks.add(name, words in str(exc), str(exc))
        else:
            checks.add(name, False, 'accepted')

    scene = synthetic_disk()
    n = len(scene.positions)
    with tempfile.TemporaryDirectory() as folder:
        path = film_viewer.write_film_viewer(Path(folder) / 'film', scene, title='</script> & film',
                                             figure={'view': {'show': 'thickness', 'zoom': 2.0}})
        text = Path(path).read_text(encoding='utf-8')
    data = json.loads(re.search(r'id="film-data"[^>]*>(.*?)</script>', text, re.S).group(1))
    checks.add('title kept, html added', path.endswith('film.html') and data['title'] == '</script> & film', path)
    checks.add('no address of another site', not re.search(r'(src|href)\s*=\s*["\']?(https?:)?//', text))
    checks.add('opening view', data['figure']['view'] == {'show': 'thickness', 'zoom': 2.0}, str(data['figure']))
    scale = data['length_scale']
    film = data['film']
    places = decoded(film['positions'], '<f4').reshape(n, 3) * scale
    checks.add_error('positions', np.abs(places - scene.positions).max() / scene.size(), 1e-6)
    checks.add('cells', np.array_equal(decoded(film['cells'], '<u4').reshape(-1, 3), scene.cells))
    checks.add_error('thickness', np.abs(decoded(film['thickness'], '<f4') / scene.thickness - 1.0).max(), 1e-6)
    wave = data['waves'][0]
    eta = decoded(wave['eta']['data'], '<i2').reshape(n, 2) * wave['eta']['scale'] / 32767
    checks.add_error('wave', np.abs(eta[:, 0] + 1j * eta[:, 1] - scene.waves[0].eta).max(), 1e-4)
    stored = data['snapshots']['change']
    change, given = decoded(stored['data'], '<i2').reshape(-1, n) * stored['scale'] / 32767, scene.snapshots.thickness
    checks.add_error('run in time', np.abs(change - (given - scene.thickness)).max() / np.abs(change).max(), 1e-4)
    checks.add('vortices', [vortex['quanta'] for vortex in data['vortices']] == [1, -1]
                and len(data['vortices'][0]['path']) == len(scene.vortices[0].path), str(data['vortices'])[:80])

    path = np.asarray(scene.vortices[0].path)[[0, -1]]
    flow = FilmMovingFlow(np.array([0.0, 1.0]), np.stack([scene.flow, 0.5 * scene.flow]),
                          np.stack([path, np.full((2, 3), np.nan)], axis=1), np.full((2, 2), -1), np.zeros((2, 0)))
    still = dataclasses.replace(scene, snapshots=None, moving_flow=flow)
    moving = film_viewer.film_page_data(still)['moving_flow']
    speeds = decoded(moving['velocity']['data'], '<i2').reshape(2, n, 3) * moving['velocity']['scale'] / 32767
    checks.add_error('flow of moving vortices', np.abs(speeds - flow.velocity).max() / np.abs(scene.flow).max(), 1e-4)
    checks.add('places of its vortices', moving['positions'][1][1] == [None] * 3
                and np.allclose(np.array(moving['positions'][1][0]) * scale, path[1]), str(moving['positions']))

    refused('temperature without heat', 'heat_signal', view={'show': 'temperature'})
    warmth = np.stack([k * scene.positions[:, 0] for k in range(len(scene.snapshots.times))])
    warm = FilmScene.from_arrays(dataclasses.replace(
        scene, snapshots=dataclasses.replace(scene.snapshots, temperature=warmth)).to_arrays())
    stored = film_viewer.film_page_data(warm, figure={'view': {'show': 'temperature'}})['snapshots']['temperature']
    checks.add_error('temperature', np.abs(decoded(stored['data'], '<i2').reshape(-1, n) * stored['scale'] / 32767
                                           - warmth).max() / np.abs(warmth).max(), 1e-4)

    refused('energy without traps', 'no traps', view={'show': 'energy'})
    radius = 0.5 * scene.size()                # per sense a bowl in its half of the film, 4 K at the pass
    centers = [np.array([side * 0.5 * radius, 0.0, 0.0]) for side in (1, -1)]
    bowls = [4.0 * ((scene.positions - center)[:, :2] ** 2).sum(axis=1) / (0.25 * radius) ** 2 for center in centers]
    bottom = 5.0 * K_B
    trapped = dataclasses.replace(
        scene, light=np.linspace(0.0, 1.0, n), light_heating_left_out=True,
        traps=[FilmTrap(center, center + [0.0, 0.25 * radius, 0.0], 4.0 * K_B, 0.5, sense=sense, way_out='outer_edge',
                        number=number, friction=1e-6, **({'time_held': 3600.0, 'escape': 'heat'} if number else {}))
               for center, sense, number in zip(centers, (1, -1), (1, 0))],
        vortex_energies=[FilmVortexEnergy(sense, bottom + K_B * bowl, bottom) for sense, bowl in zip((1, -1), bowls)])
    page = film_viewer.film_page_data(trapped, figure={'view': {'show': 'energy', 'trap': 2}})
    kelvin = [decoded(energy['kelvin'], '<f4') for energy in page['energies']]
    checks.add_error('energy of a vortex', max(np.abs(a - b).max() / b.max() for a, b in zip(kelvin, bowls)), 1e-6)
    checks.add('traps', [(trap['number'], trap['map'], round(trap['over_heat'], 9), bool(trap['text']))
                         for trap in page['traps']] == [(1, 0, 8.0, True), (0, 1, 8.0, False)], str(page['traps']))
    checks.add('time held says what it leaves out', page['traps'][0]['text'].endswith('without heating by the light'),
               page['traps'][0]['text'])

    refused('splitting without a map', 'vortex_signal', view={'show': 'signal'})
    split = FilmScene.from_arrays(dataclasses.replace(
        scene, vortex_signals=[FilmVortexSignal([1, 2], 8.2e4, 1e7 * scene.positions[:, 0])]).to_arrays())
    signal, = film_viewer.film_page_data(split, figure={'view': {'show': 'signal', 'wave': 1}})['signals']
    checks.add_error('splitting by one vortex', np.abs(decoded(signal['hertz'], '<f4') / (
        1e7 * np.abs(scene.positions[:, 0]).max()) - scene.positions[:, 0] / np.abs(scene.positions[:, 0]).max()).max(),
        1e-6)

    refused('unknown setting', 'axis_font', axis_font=3)
    refused('unknown view setting', 'colour', view={'colour': 'wave'})
    refused('wave that is not there', 'waves [1]', view={'wave': 7})
    refused('view out of range', 'zoom', view={'zoom': 0.0})

    limit, film_viewer.MAX_FILM_NODES = film_viewer.MAX_FILM_NODES, n // 4
    try:
        thin = film_viewer.film_page_data(scene)
    finally:
        film_viewer.MAX_FILM_NODES = limit
    places = decoded(thin['film']['positions'], '<f4').reshape(-1, 3) * thin['length_scale']
    nearest = np.abs(places[:, None] - scene.positions[None]).max(axis=2).min(axis=1)
    cells = decoded(thin['film']['cells'], '<u4').reshape(-1, 3)
    corners = places[cells][:, :, :2]
    first, second = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    area = 0.5 * np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]).sum()
    checks.add('thinned to real nodes, said so', len(places) <= n // 4 and nearest.max() < 1e-6 * scene.size()
                and any('film nodes' in note for note in thin['notes']), f'{len(places)} of {n}, {thin["notes"]}')
    checks.add_relative('area of the thinned film', area, np.pi * (0.5 * scene.size()) ** 2, 0.2)

    ring = film_viewer.film_page_data(synthetic_sphere(order=2))
    checks.add('outline', ring['kind'] == 'outline' and ring['order'] == 2 and ring['film']['corners'] == 2,
                str((ring['kind'], ring['order'])))
    sphere = synthetic_sphere(order=2)
    rise = np.arange(1.0, 1.0 + len(sphere.waves))[:, None] * (3.0 - 4.0j)
    corner = FilmCorner(sphere.positions[:1], np.array([1e-6]), np.array([1e-6]), np.eye(3)[None, [0, 2]], rise=rise)
    given = film_viewer.film_page_data(dataclasses.replace(sphere, corners=[corner]))['corners'][0]
    found = decoded(given['rise'], '<f4').reshape(-1, 1, 2)
    checks.add_error('depth of a square corner', decoded(given['depth'], '<f4')[0] / 1e-6 - (np.sqrt(2.0) - 1.0), 1e-6)
    checks.add_error('its rise in the waves', np.abs(found[..., 0] + 1j * found[..., 1] - rise).max(), 1e-6)
    return checks.result()


def _check_curves(_results):
    from ..viz import curve_viewer
    checks = SubChecks()
    x = np.linspace(1.5e-6, 1.6e-6, 7)
    level = np.where(np.arange(7) == 3, np.nan, 1e3 * x)
    curve = {'kind': 'xy', 'x': x, 'series': {'a </script> b': level, 'field': level + 1j}, 'x_label': 'Wavelength',
             'x_unit': 'm', 'y_label': 'Level', 'notes': ['a note']}
    table = {'kind': 'table', 'columns': ['mode', 'frequency', 'name'], 'units': ['1', 'Hz', ''],
             'rows': [[1, 2.5e6, '(0,1)'], [2, None, '=x'], [3, float('inf'), None]]}
    plots = [curve_viewer.CurvePlot(label, result, notes=tuple(result.get('notes', ())))
             for label, result in (('curves', curve), ('rows', table))]
    with tempfile.TemporaryDirectory() as folder:
        text = Path(curve_viewer.write_curve_viewer(Path(folder) / 'em.trans', plots, title='<b>')).read_text('utf-8')
        checks.add('dots of the name kept', (Path(folder) / 'em.trans.html').is_file())
    checks.add('no address of another site', not re.search(r'(src|href)\s*=\s*["\']?(https?:)?//', text))
    data = json.loads(re.search(r'type="application/json"[^>]*>(.*?)</script>', text, re.S).group(1))
    drawn, rows = data['plots']

    def numbers(column):
        return np.frombuffer(base64.b64decode(column['data']), dtype='<f8')

    names = [column['name'] for column in drawn['columns']]
    checks.add('names and notes kept', names == ['Wavelength', 'a </script> b', 'field (real part)',
                                                 'field (imaginary part)'] and 'a note' in str(drawn['notes']), str(names))
    checks.add('numbers of the curves', all(np.array_equal(numbers(column), given, equal_nan=True) for column, given in
                                            zip(drawn['columns'], (x, level, level, np.ones(7)))))
    checks.add('numbers of the table', np.array_equal(numbers(rows['columns'][1]), [2.5e6, np.nan, np.inf], equal_nan=True)
               and rows['columns'][2]['cells'] == ['(0,1)', '=x', None], str(rows['columns'])[:300])
    try:
        curve_viewer.curve_page_data(plots, figure={'colorbar': 'right'})
    except ValueError as exc:
        checks.add('unknown setting', 'colorbar' in str(exc), str(exc))
    else:
        checks.add('unknown setting', False, 'accepted')
    _check_field_line(checks)
    _check_run_page(checks, plots, data)
    _check_derived_units(checks)
    return checks.result()


def _check_field_line(checks):
    """viz.common.field_line, drawn_cuts and the curve page of a field one cell wide: a row along x, a column along y
    on graded cells, a map (no line), the cuts of a 3D window one cell thick."""
    from types import SimpleNamespace
    from ..api.curve_pages import write_line_field_page
    from ..core.renderer import FieldInfo
    from ..viz.common import drawn_cuts, field_line
    from .field_data import FieldData
    heights = np.array([1e-6, 2e-6, 4e-6])

    def cut(shape, **given):
        return FieldData('heat', 'T', np.arange(np.prod(shape), dtype=np.float32).reshape(shape), (0.0, 4e-6, 0.0, 6e-6),
                         FieldInfo('T', 'Temperature', 'K'), 0.0, None, **given)

    row, column = field_line(cut((4, 1))), field_line(cut((1, 3), y_centers=heights, axes=('x', 'z')))
    checks.add('field line: axis, cells, ends', row.axis == 'x' and np.allclose(row.centres, [5e-7, 1.5e-6, 2.5e-6, 3.5e-6])
               and column.axis == 'z' and np.array_equal(column.centres, heights) and column.ends == (0.0, 6e-6),
               f'{row}, {column}')
    checks.add('field line: none for a map', field_line(cut((4, 3))) is None)
    checks.add('cuts drawn: the maps, else the longest line', drawn_cuts([cut((4, 1)), cut((4, 3))]) == [1]
               and drawn_cuts([cut((1, 1)), cut((1, 3))]) == [1])
    with tempfile.TemporaryDirectory() as folder:
        text = Path(write_line_field_page(SimpleNamespace(_page_title=lambda _: ''), Path(folder) / 'line', 'heat.T',
                                          [('1 s', column), ('2 s', column)], 'Temperature', 'K')).read_text('utf-8')
    drawn, = json.loads(re.search(r'type="application/json"[^>]*>(.*?)</script>', text, re.S).group(1))['plots']
    checks.add('field line: a curve per state', [item['name'] for item in drawn['columns']] == ['z', '1 s', '2 s']
               and np.array_equal(np.frombuffer(base64.b64decode(drawn['columns'][1]['data']), dtype='<f8'), [0, 1, 2]),
               str(drawn)[:300])


def _check_run_page(checks, plots, data):
    """The page of a run round the curve page of plots (its data): texts escaped, parts unchanged, limits in words; and
    which cases api.run_page shows above its size limit."""
    from ..api.run_page import _make_cases
    from ..viz.curve_viewer import write_curve_viewer
    from ..viz.page_common import PageParts
    from ..viz.run_page import MET, MISSED, ByUnit, Column, Dots, Number, RunPage, write_run_page
    parts = PageParts()
    for _ in range(2):
        write_curve_viewer(parts, plots, title='<b>')
    numbers = [Number(1.5, MET), Number(3.0, MISSED), Number(None)]
    warm = Number(300.0, temperature=True)
    page = RunPage(title='</title><b>', description=('<p>drawn</p>', ''), errors=['<i>lost</i>'],
                   cases=[('T = 1', 0), ('<u>', 1)], case_name='T',
                   dots=[Dots('gap', 'um', None, 2.0, [('<hot>', number) for number in numbers])],
                   columns=[Column('Run', text=True), Column('gap', 'um'), Column('T', ByUnit('K', '°C'))],
                   rows=[['<hot>', number, warm] for number in numbers])
    with tempfile.TemporaryDirectory() as folder:
        text = Path(write_run_page(Path(folder) / 'run', page, parts)).read_text('utf-8')
    checks.add('run page: no address of another site', not re.search(r'(src|href)\s*=\s*["\']?(https?:)?//', text))
    body = text[:text.index('<script')]
    checks.add('run page: texts escaped', '<p>drawn</p>' in body and '&lt;i&gt;lost' in body
               and not re.search('<(b|i|u|hot)>', body))
    stored = re.findall(r'id="(?:templates|part-\d)"[^>]*>(.*?)</script>', text, re.S)
    template, marker = json.loads(stored[0])['curve_viewer.html']
    checks.add('run page: one template, every part unchanged', template.count(marker) == 1 and len(stored) == 3
               and all(json.loads(part) == data for part in stored[1:]), f'{len(stored)} scripts')
    checks.add('run page: a temperature in both units', body.count('in-k">300<') == 3 and body.count('in-c">26.85<') == 3
               and 'in-c">°C<' in body, f"{body.count('26.85')}")
    checks.add('run page: limits in words', body.count('limit met') == 2 and body.count('limit missed') == 2
               and body.count('n/a') >= 2, f"{body.count('limit met')}, {body.count('limit missed')}")

    def case(index):
        def make():
            if index == 1:
                raise ValueError('no value')
            parts.parts.append(('curve_viewer.html', 'x' * 100))
        return f'case {index}', make, None

    notes, told = [], []
    parts.parts.clear()
    shown = [index for index, _ in _make_cases('heat.T', [case(index) for index in range(7)], parts, 300, notes, told,
                                               False)]
    checks.add('run page: fewer cases above the limit, said so', len(shown) <= 3 and {0, 6} <= set(shown)
               and len(parts.parts) == len(shown) and any('of 7 cases' in text for _, text in told) and len(notes) == len(
                   told), f'{shown}, {told}')
    notes, told = [], []
    parts.parts.clear()
    shown = [index for index, _ in _make_cases('heat.T', [case(index) for index in range(3)], parts, 300, notes, told,
                                               False)]
    checks.add('run page: a case that fails is named', shown == [0, 2] and 'case 1' in str(notes), f'{shown}, {told}')


def _check_derived_units(checks):
    """Units of derived values (model.derived_units): the value of a field or probe unchanged has its unit and is a
    temperature, a difference and a formula are not, `unit` goes before both; the sweep has one plot per unit."""
    from ..api.curve_pages import derived_series_plots, sweep_derived_plots
    from .derived_units import derived_temperatures, derived_units
    from .spec import DerivedValueSpec, DomainSpec, ModelSpec, PhysicsSpec
    spec = ModelSpec(domain=DomainSpec(size_x=1.0, size_y=None), physics=[PhysicsSpec('heat', 'heat')], derived_values=[
        DerivedValueSpec('hottest', 'T', [], 'max'), DerivedValueSpec('rise', 'T - 300', [], 'max'),
        DerivedValueSpec('loss', 'T*2', [], 'integral', unit='W/m'), DerivedValueSpec('last', 'values', [], 'last', 'heat.probe'),
        DerivedValueSpec('change', 'values - 300', [], 'last', 'heat.probe', unit='K'),
        DerivedValueSpec('ratio', 'T/300', [], 'max', unit='1'),   # no unit is written
        DerivedValueSpec('reached', 'T', [], 'max', over_time='rises_to', level=310.0),
        DerivedValueSpec('crossed', 'values', [], 'rises_to', 'heat.probe', level=310.0)])
    summary = {'results': {'heat.probe': {'kind': 'timeseries', 'unit': 'K', 'temperature': True}}}
    units, hot = derived_units(spec, summary), derived_temperatures(spec, summary)
    checks.add('derived units', units == {'hottest': 'K', 'loss': 'W/m', 'last': 'K', 'change': 'K', 'reached': 's',
                                       'crossed': 's'}
               and hot == {'hottest', 'last'}, f'{units}, {hot}')
    sweep = {'parameter': 'p', 'values': [1.0, 2.0], 'derived': {name: [1.0, 2.0] for name in (*units, 'rise')}}
    drawn = [(sorted(plot.result['series']), plot.result['temperature'])
             for plot in sweep_derived_plots(sweep, units, hot)]
    checks.add('derived plots by unit', drawn == [(['hottest', 'last'], True), (['crossed', 'reached'], False),
                                                  (['loss'], False), (['change'], False), (['rise'], False)], str(drawn))
    along = derived_series_plots({'kind': 'xy', 'x': [0.0, 1.0], 'y_label': 'Derived value', 'series': sweep['derived']}, units,
                                 hot)
    checks.add('derived series by unit', [(sorted(plot.result['series']), plot.result['temperature']) for plot in along] == drawn,
               str([plot.label for plot in along]))


FILM_PAGE_SELFTEST_CASES = (
    SelfTestCase(
        name='curve_page',
        label='Page of curves and tables, page of a run: numbers, names and gaps arrive unchanged',
        description='CPU checks of viz.curve_viewer on a made-up xy and a table result (no model run, no picture): one '
                    'file without outside addresses that holds every number, NaN, inf, empty and text cell and the '
                    'parts of complex curves; an unknown setting is refused. A field one cell wide is a curve '
                    '(viz.common.field_line). viz.run_page round it: texts escaped, parts '
                    'unchanged, limits met and missed, temperatures in K and degrees C, fewer cases above the size '
                    'limit. Units of derived values and their sweep plots by unit. error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_curves),
    SelfTestCase(
        name='film_page',
        label='Helium film page: the scene arrives unchanged, thinning, refused settings',
        description='CPU checks of viz.film_viewer on made-up scenes (no model run, no picture): the written page is '
                    'one file without outside addresses whose data give back the positions, cells, thickness (1e-6), '
                    'the wave, the run in time and the flow of moving vortices (int16, 1e-4), the vortices, depth and '
                    'rise of a corner, the energy of a vortex over its place, the splitting by one and the traps; a film above the node '
                    'limit keeps real nodes, its area to 20 % and says so; '
                    'unknown settings, a wave that is not there and values out of range are refused. error = number '
                    'of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_page),
)
