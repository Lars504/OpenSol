"""Self-test of the helium film page (viz.film_viewer): the written page holds the scene's own numbers, large films are
thinned to real nodes, wrong settings are refused. A made-up scene, no model run, no picture."""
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
    from ..viz.film_scene import (FilmCorner, FilmMovingFlow, FilmScene, FilmTrap, FilmVortexEnergy, synthetic_disk,
                                  synthetic_sphere)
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


FILM_PAGE_SELFTEST_CASES = (
    SelfTestCase(
        name='film_page',
        label='Helium film page: the scene arrives unchanged, thinning, refused settings',
        description='CPU checks of viz.film_viewer on made-up scenes (no model run, no picture): the written page is '
                    'one file without outside addresses whose data give back the positions, cells, thickness (1e-6), '
                    'the wave, the run in time and the flow of moving vortices (int16, 1e-4), the vortices, depth and '
                    'rise of a corner, the energy of a vortex over its place and the traps; a film above the node '
                    'limit keeps real nodes, its area to 20 % and says so; '
                    'unknown settings, a wave that is not there and values out of range are refused. error = number '
                    'of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_page),
)
