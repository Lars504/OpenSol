"""Self-tests of hole_filling 'automatic' (hole_states.py): holes that fill and empty by themselves against the same states
drawn with filled_volume, their hysteresis, and what in a drawing is a hole."""
# Hole of radius R in a thick plate, long against R: the film d on flat faces that closes it is d = (alpha / |mu_c|)^(1/3)
# with mu_c of selftests_filling._limit, 4.53 nm at R = 100 nm; a full one empties at |mu| = 2 x 0.9 s / R, s = sigma / rho:
# d = (alpha R / (1.8 s))^(1/3), 3.91 nm at 100 nm, 3.30 nm at 60 nm. With 60 nm it closes at 3.75 nm.
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ParameterSpec,
                           RefinementSpec, StudySpec, SweepSpec)
from .selftests import _ALPHA, _GRAVITY, _OUTLINE, _PHYSICS, _TABLE, _column, _film, _spec, _triangles
from .selftests_filled import (_COUPLING, _HOLE, _NM, _PUSH, _SURFACE, _fill, _hole_film, _light_model, _mirrored_plate,
                               _mode_numbers, _pressure, _refused)
from .selftests_filling import _S, _beside_edge, _limit

_HOLES = 'holes'
_AUTOMATIC = {'hole_filling': 'automatic'}
_ROUND_OFF = 1e-10


def _flat(potential):
    """[m] film on a flat face at mu < 0."""
    return (_ALPHA / -potential) ** (1.0 / 3.0)


def _limits(radius) -> tuple:
    """(fills above, empties below) [m] of the header."""
    return _flat(_limit(radius)[1]), _flat(-1.8 * _S / radius)


def _automatic(history, refused=()):
    """setting of _hole_film and _mirrored_plate: what filled=True draws full becomes a hole that decides by itself."""
    def setting(film):
        from .hole_states import HolePlace, HoleStates
        (name, mask), = film._filled
        film._filled.clear()
        film.holes = HoleStates(history, [HolePlace(name, mask, True, np.zeros_like(mask))], refused)
    return setting


# ---- superfluid_film_hole_states (no runs)
_SWEEP = (3.6, 4.2, 5.5, 3.8, 4.4, 4.7)    # [nm] around the limits 3.91 and 4.53 nm
_FULL = {'adding': (0, 0, 1, 0, 0, 1), 'removing': (0, 1, 1, 0, 1, 1)}


def _check_states(results_by_name):
    checks = SubChecks()
    drawn, kept = {}, {}

    def twin(thickness, full):
        if (thickness, full) not in drawn:
            drawn[thickness, full] = _hole_film(thickness * _NM, filled=bool(full))
            drawn[thickness, full].solve_eigenfrequencies(2)
        return drawn[thickness, full]
    for history, expected in _FULL.items():
        film = _hole_film(_SWEEP[0] * _NM, setting=_automatic(history))
        kept[history], first = film, {}
        for thickness in (*_SWEEP, *_SWEEP[::-1]):
            film.filling = _pressure(thickness * _NM)
            film.invalidate()
            before = film.n_solves
            film.step()
            values = film.profile.thickness, int(film.holes.full.sum()), film.holes.passes, film.n_solves - before
            if thickness not in first:
                first[thickness] = values
                continue
            checks.add(f'{history}_{thickness}_any_order', np.array_equal(values[0], first[thickness][0])
                       and values[1:] == first[thickness][1:])
        states = tuple(first[thickness][1] for thickness in _SWEEP)
        checks.add(f'{history}_states', states == expected, states)
        solves = max(entry[3] for entry in first.values())
        checks.add(f'{history}_one_solve', solves == 1, solves)              # besides the one that fails when a hole fills
        for thickness, full in ((3.6, 0), (4.2, history == 'removing'), (5.5, 1)):
            film.filling = _pressure(thickness * _NM)
            film.invalidate()
            film.solve_eigenfrequencies(2)
            other = twin(thickness, int(full))
            checks.add_error(f'{history}_{thickness}_thickness', float(np.abs(
                film.profile.thickness / other.profile.thickness - 1.0).max()), _ROUND_OFF)
            checks.add_error(f'{history}_{thickness}_frequencies', float(np.abs(
                _mode_numbers(film)[0] / _mode_numbers(other)[0] - 1.0).max()), _ROUND_OFF)
        row, = film.holes.table(film)
        fills, empties = _limits(_HOLE)
        checks.add_relative(f'{history}_fills_above', row['fills_above'], fills, 1e-3)       # the potential height: exact mu
        checks.add_relative(f'{history}_empties_below', row['empties_below'], empties, 1e-9)
        checks.add_relative(f'{history}_flat_film', row['flat_film'], 5.5 * _NM, 1e-9)
        checks.add_relative(f'{history}_slope', row['slope'], 0.9 * (empties / (5.5 * _NM)) ** 3, 1e-9)

    # a snapshot of an open hole shown while it is full, and back
    film = kept['adding']
    film.filling = _pressure(4.2 * _NM)
    film.invalidate()
    film.solve_eigenfrequencies(1)
    scalars, opened = film.scalars(), film.solution_state()
    film.filling = _pressure(5.5 * _NM)
    film.invalidate()
    film.solve_eigenfrequencies(1)
    live, waves, shown = film.solution_state(), film.eigen_solve, film.fem_field('film_eta_re')
    film.restore_solution(opened)
    checks.add('snapshot', film.scalars() == scalars and film.scalars()['holes_open'] == 1.0, film.scalars())
    checks.add('snapshot_layout', np.array_equal(film.fem_field('film_eta_re')[0].element_dofs, shown[0].element_dofs))
    film.restore_solution(live)
    checks.add('back', film.eigen_solve is waves and film.holes.full.all()
               and np.array_equal(film.fem_field('film_eta_re')[1], shown[1]))

    # all the helium in one volume: emptied from full, the state of the gas pressure; added, there is too little to fill it
    full = twin(5.5, 1)
    held = float(full.profile.volume.sum()) + full.bulk_volume
    for share, state in ((1.0, 1), (0.99 * full.bulk_volume / held, None)):
        if state is None:
            _refused(checks, 'volume_refused', 'filled volumes alone hold',
                     lambda: _hole_film(None, volume=share * held, setting=_automatic('removing')))
            continue
        film = _hole_film(None, volume=held, setting=_automatic('removing'))
        checks.add_error('volume_full', float(np.abs(film.profile.thickness / full.profile.thickness - 1.0).max()), 1e-6)
    thin = float(twin(4.2, 0).profile.volume.sum())
    film = _hole_film(None, volume=thin, setting=_automatic('adding'))
    checks.add('volume_open', not film.holes.full.any())
    checks.add_error('volume_open_film', float(np.abs(
        film.profile.thickness / twin(4.2, 0).profile.thickness - 1.0).max()), 1e-6)

    # what filled volumes refuse stays possible until a hole fills
    refusing = _automatic('adding', ('no heat in a hole',))
    checks.add('refused_open', not _hole_film(4.2 * _NM, setting=refusing).holes.full.any())
    _refused(checks, 'refused_full', "no heat in a hole. hole_filling 'automatic'",
             lambda: _hole_film(5.5 * _NM, setting=refusing))
    _refused(checks, 'refused_removing', "'automatic' (removing)",
             lambda: _hole_film(5.5 * _NM, setting=_automatic('removing', ('no heat in a hole',))))

    # 3D, the hole cut by mirror planes: one, two in one plate that fill in one pass, and two closed at one end, which fill
    # from there without a failed solve and know one limit only
    everything = ((0, 0.0), (1, 0.0), (2, 0.0))
    for name, planes, kind, passes in (('hole', (), 'hole', 2), ('pair', (everything[0], (0, 2.0)), 'hole', 2),
                                       ('blind', everything[2:], 'blind', 1)):
        for thickness, full in ((3.0, False), (5.0, True)):
            given = {'count': 0, 'filled': kind, 'filling': _pressure(thickness * _NM)}
            film = _mirrored_plate(planes, setting=_automatic('adding'), **given)
            reference = _mirrored_plate(planes, **given) if full else None
            same = full == film.holes.full.all() == film.holes.full.any() and film.holes.passes == (passes if full else 1)
            checks.add(f'solid_{name}_{thickness}', same and (reference is None or np.array_equal(
                film.profile.thickness, reference.profile.thickness)), [film.holes.full.tolist(), film.holes.passes])
        for row, mouth in zip(film.holes.table(film), (film.filled.mouths[0], film.filled.mouths[-1])):
            expected = _flat(-0.9 * _S * mouth.perimeter / mouth.area)
            checks.add_relative(f"solid_{name}_empties_{row['centre'][0]:.2g}_{row['centre'][2]:.2g}", row['empties_below'],
                                expected, 1e-9)
            checks.add(f"solid_{name}_one_limit_{row['centre'][0]:.2g}_{row['centre'][2]:.2g}",
                       (row['fills_above'] == row['empties_below']) == (kind == 'blind'))
    return checks.result()


# ---- superfluid_film_holes_found: two plates one above the other with holes of 60 and 100 nm in the middle, (r, z), under
# fills of gas: 0.15 nm on a flat face each (measured point of the cell)
_SMALL, _RIM, _THICK, _GAP, _STEP = 60e-9, 250e-9, 600e-9, 150e-9, 0.15
_DISK = 1e-6
_FILLS = (37, 22, 28)                      # 5.55, 3.30 and 4.20 nm; the holes close at 3.71 and 4.48 nm if long
_WINDOW = {'size_x': 1.2 * _RIM, 'size_y': 2.0 * _THICK + 3.0 * _GAP}
_CELL = {'filling': 'helium_dose', 'gravity': _GRAVITY, **_AUTOMATIC}


def _rectangle(name, radius, z0, z1):
    return GeometrySpec(name, 'rectangle', {'x0': 0.0, 'y0': z0, 'x1': radius, 'y1': z1})


def _stack(title, geometry, films, materials=(), study=None, features=(), **settings):
    table = () if settings.get('hole_filling') == 'drawn' else (FeatureSpec(_HOLES, 'hole_table'),)
    spec = _spec(title, DomainSpec(**_WINDOW), _triangles(20.0 * _NM), _OUTLINE, {**_CELL, **settings},
                 [_film(*films), *table, *features], study or StudySpec(type=STATIONARY_STUDY), geometry, materials)
    names = ['film_volume', 'bulk_volume'] + ['holes_full', 'holes_open'] * bool(table)
    spec.derived_values = [DerivedValueSpec(name, f'{_PHYSICS}_{name}') for name in names]
    return spec


def _found_specs():
    from ...fem.gmsh_io import find_gmsh
    low, high = _GAP, 2.0 * _GAP + _THICK
    plates = [_rectangle('lower', _RIM, low, low + _THICK), _rectangle('upper', _RIM, high, high + _THICK)]
    bores = [_rectangle('narrow', _SMALL, low, low + _THICK), _rectangle('wide', _HOLE, high, high + _THICK)]
    # the cutting shapes stick out of the plates; a room of vacuum lies around everything
    tools = [_rectangle('narrow', _SMALL, low - 0.3 * _GAP, low + _THICK),
             _rectangle('wide', _HOLE, high, high + 1.3 * _THICK)]
    chip = [GeometrySpec(name, 'difference', {'base': base, 'subtract': [tool]})
            for name, base, tool in (('chip', 'lower', 'narrow'), ('lid', 'upper', 'wide'))]
    room = _rectangle('room', _WINDOW['size_x'], 0.0, _WINDOW['size_y'])
    sweep = StudySpec(type=STATIONARY_STUDY, sweep=SweepSpec('n_fills', list(_FILLS)))
    waves = StudySpec(type='eigenfrequency', settings={'n_resonances': 3})
    modes, empty = (FeatureSpec(_TABLE, 'resonance_table'),), [MaterialSpec('vacuum', selection=['narrow', 'wide'])]
    specs = {
        'cut': _stack('holes cut out of two plates', [room, *plates, *tools, *chip], ('chip', 'lid'),
                      [MaterialSpec('vacuum', selection=['room']),
                       MaterialSpec('glass', properties={'alpha_vdw': _ALPHA}, selection=['chip', 'lid'])], sweep,
                      fills='n_fills'),
        'painted': _stack('the same holes drawn as objects', [*plates, *bores], ('lower', 'upper'), empty, sweep,
                          fills='n_fills'),
        'waves': _stack('one of two holes full by itself', [*plates, *bores], ('lower', 'upper'), empty, waves, modes,
                        fills=28),
        'drawn': _stack('one of two holes drawn full', [*plates, *bores], ('lower', 'upper'), empty, waves,
                        (*modes, _fill('narrow')), fills=28, hole_filling='drawn'),
        'copies': _stack('an array of a plate with a hole', [
            plates[0], _rectangle('bore', _HOLE, low, low + _THICK),
            _rectangle('notch', _RIM + _NM, low + 0.4 * _THICK, low + 0.6 * _THICK),
            _rectangle('core', 0.8 * _RIM, 0.0, high),
            GeometrySpec('groove', 'difference', {'base': 'notch', 'subtract': ['core']}),
            GeometrySpec('cut_plate', 'difference', {'base': 'lower', 'subtract': ['bore', 'groove']}),
            GeometrySpec('plates', 'array', {'base': 'cut_plate', 'nx': 1, 'ny': 2, 'pitch_x': 1e-6, 'pitch_y': high - low}),
            GeometrySpec('cup', 'rectangle', {'x0': 0.7 * _RIM, 'x1': 1.1 * _RIM, 'y0': low + 0.7 * _THICK,
                                              'y1': low + 0.8 * _THICK})],
            ('plates',), [MaterialSpec('vacuum', selection=['cup'])], fills=28, helium_history='removing')}
    for name in ('cut', 'painted'):
        specs[name].parameters = [ParameterSpec('n_fills', _FILLS[0])]
    # at the sharp edges shorter than the healing length of the thinnest film, 5.6 nm: no warning at all is expected
    for name in ('cut', 'painted', 'waves', 'drawn'):                        # one mesh: they are compared to round-off
        specs[name].meshes[0].size_points = [[radius, z, 5.0 * _NM] for plate, hole in ((low, _SMALL), (high, _HOLE))
                                             for radius in (hole, _RIM) for z in (plate, plate + _THICK)]
    # wide disks that share one volume, enough for 4.2 nm on all faces, the wide wall (6.5 nm) and the narrow hole: with
    # both open 4.4 nm, too thick for the narrow hole; with both full 3.4 nm, too thin for the wide one. The film is
    # thinner at the four outer edges and the two of the open hole
    disks = [_rectangle(name, _DISK, z, z + _THICK) for name, z in (('lower', low), ('upper', high))]
    faces = 2.0 * math.pi * (2.0 * _DISK ** 2 - _SMALL ** 2 - _HOLE ** 2) + 4.0 * math.pi * _DISK * _THICK
    held = faces * 4.2 * _NM + 2.0 * math.pi * _HOLE * _THICK * 6.5 * _NM + math.pi * _SMALL ** 2 * _THICK
    held -= 2.0 * _beside_edge(4.2 * _NM)[1] * 2.0 * math.pi * (4.0 * _DISK + 2.0 * _HOLE)
    for history in ('adding', 'removing'):
        name = f'shared_{history}'
        specs[name] = _stack('two holes that share one volume', [*disks, *bores], ('lower', 'upper'), empty,
                             filling='volume', volume=held, helium_history=history)
        specs[name].domain.size_x, specs[name].meshes[0].dx = 1.1 * _DISK, 30.0 * _NM
    if find_gmsh() is not None:
        specs['solid'] = _crystal('gmsh')
        specs['solid_drawn'] = _crystal('gmsh', drawn=True)
    specs['stairs'] = _crystal('builtin')
    specs['stairs'].solver_defaults.model_check = 'warning'     # a film on steps is refused
    return specs


def _crystal(mesher, drawn=False):
    """A slab over two cells of a square lattice of round holes, cut by the sides of the model (3D)."""
    pitch, thick = 3.0 * _HOLE, 3.0 * _HOLE
    ends = {'z0': _HOLE, 'z1': _HOLE + thick}
    mesh = MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='nonuniform', dx=100 * _NM, max_ratio=1.6, mesher=mesher,
                    geometry_order=2 if mesher == 'gmsh' else 1, refinements=[RefinementSpec('row', 45 * _NM)])
    geometry = [GeometrySpec('slab', 'box', {'x0': 0.0, 'y0': 0.0, 'x1': 2.0 * pitch, 'y1': 0.5 * pitch, **ends}),
                GeometrySpec('bore', 'circle', {'cx': 0.5 * pitch, 'cy': 0.0, 'r': _HOLE, **ends}),
                GeometrySpec('row', 'array', {'base': 'bore', 'nx': 2, 'ny': 1, 'pitch_x': pitch, 'pitch_y': pitch})]
    if not drawn:
        geometry.append(GeometrySpec('crystal', 'difference', {'base': 'slab', 'subtract': ['row']}))
    spec = _spec(f'photonic crystal ({mesher})',
                 DomainSpec(size_x=2.0 * pitch, size_y=0.5 * pitch, size_z=thick + 2.0 * _HOLE), mesh, _SURFACE, {**_CELL, 'fills': _FILLS[0], 'hole_filling': 'drawn' if drawn else 'automatic'},
                 [_film('slab' if drawn else 'crystal'), *([_fill('row')] if drawn else [FeatureSpec(_HOLES, 'hole_table')]),
                  FeatureSpec(_TABLE, 'resonance_table'), FeatureSpec('surface', 'film_surface')],
                 StudySpec(type='eigenfrequency', settings={'n_resonances': 2}), geometry,
                 [MaterialSpec('vacuum', selection=['row'])] if drawn else [])
    spec.derived_values = [DerivedValueSpec(name, f'{_PHYSICS}_{name}')
                           for name in ('film_volume', 'bulk_volume', 'mouth_slope')]
    return spec


def _model_errors(spec) -> str:
    from ...model.validate import validate
    return ' | '.join(issue.message for issue in validate(spec) if issue.level == 'error')


def _warnings(results) -> str:
    return ' | '.join(results.summary().get('warnings') or [])


def _check_found(results_by_name):
    checks = SubChecks()
    swept = {name: results_by_name[name].summary()['sweep']['derived'] for name in ('cut', 'painted')}
    bores = [math.pi * radius ** 2 * _THICK for radius in (_SMALL, _HOLE)]
    for name, values in swept.items():
        checks.add(f'{name}_states', values['holes_full'] == [2.0, 0.0, 1.0] and values['holes_open'] == [0.0, 2.0, 1.0],
                   values['holes_full'])
        checks.add_error(f'{name}_helium', float(np.abs(
            np.array(values['bulk_volume']) / bores[1] - np.array([sum(bores), 0.0, bores[0]]) / bores[1]).max()), 1e-9)
        checks.add(f'{name}_quiet', not _warnings(results_by_name[name]), _warnings(results_by_name[name]))
        columns = {column: _column(results_by_name[name], column, _HOLES) for column in ('full', 'both_states', 'radius')}
        checks.add(f'{name}_table', columns['full'].tolist() == [1.0, 0.0] and columns['both_states'].tolist() == [0.0, 1.0],
                   {key: column.tolist() for key, column in columns.items()})
        for column, *expected in zip(('fills_above', 'empties_below'), _limits(_SMALL), _limits(_HOLE)):
            checks.add_error(f'{name}_{column}', float(np.abs(
                _column(results_by_name[name], column, _HOLES) / expected - 1.0).max()), 1e-3)
        checks.add_relative(f'{name}_flat_film', _column(results_by_name[name], 'flat_film', _HOLES)[0],
                            28 * _STEP * _NM, 1e-3)
    checks.add_error('cut_against_painted', float(np.abs(
        np.array(swept['cut']['film_volume']) / swept['painted']['film_volume'] - 1.0).max()), 1e-6)
    # one state three ways: drawn, found, and found in a sweep after others
    waves, drawn = results_by_name['waves'], results_by_name['drawn']
    checks.add_error('frequencies', float(np.abs(
        _column(waves, 'frequency', _TABLE) / _column(drawn, 'frequency', _TABLE) - 1.0).max()), _ROUND_OFF)
    checks.add_relative('sweep', swept['painted']['film_volume'][2], waves.summary()['derived']['film_volume'], 1e-12)
    checks.add('drawn_warns', 'could as well be full' in _warnings(drawn) and 'could as well' not in _warnings(waves))

    for history in ('adding', 'removing'):                       # one hole after the other, the same end from both sides
        shared = results_by_name[f'shared_{history}']
        values, held = shared.summary()['derived'], shared.spec.physics[0].settings['volume']
        radii, full = (_column(shared, column, _HOLES) for column in ('radius', 'full'))
        checks.add(f'shared_{history}_states', (full == (radii < 80.0 * _NM)).all() and full.sum() == 1.0, full.tolist())
        checks.add_relative(f'shared_{history}_volume', values['film_volume'] + values['bulk_volume'], held, 1e-9)
        checks.add_relative(f'shared_{history}_film', _column(shared, 'flat_film', _HOLES)[0], 4.2 * _NM, 2e-2)

    copies = results_by_name['copies']
    # two bores and, closed at one end, a groove around each rim: its free surface follows the round rim, which pushes with
    # sigma / (rho r) more than a flat one: empty below |mu| = 0.9 s P / A - s / r, with A / P = half the height of the groove
    names, full = [row[0] for row in copies.result(_PHYSICS, _HOLES)['rows']], _column(copies, 'full', _HOLES)
    checks.add('copies', names == ['bore', 'bore', 'groove', 'groove'] and full.tolist() == [1.0, 1.0, 0.0, 0.0], names)
    checks.add_relative('groove_empties', _column(copies, 'empties_below', _HOLES)[2],
                        _flat(-_S * (1.8 / (0.2 * _THICK) - 1.0 / _RIM)), 1e-3)
    checks.add_relative('groove_slope', _column(copies, 'slope', _HOLES)[2], 0.1 * _THICK * (
        _ALPHA / (28 * _STEP * _NM) ** 3 / _S + 1.0 / _RIM), 1e-3)
    checks.add('cup_stays_open', "1 empty place(s)" in _warnings(copies) and "'cup' near" in _warnings(copies),
               _warnings(copies))
    if 'solid' in results_by_name:
        solid, reference = (results_by_name[name].summary()['derived'] for name in ('solid', 'solid_drawn'))
        for name in ('film_volume', 'bulk_volume', 'mouth_slope'):
            checks.add_relative(f'solid_{name}', solid[name], reference[name], _ROUND_OFF)
        checks.add_error('solid_frequencies', float(np.abs(_column(results_by_name['solid'], 'frequency', _TABLE) / _column(
            results_by_name['solid_drawn'], 'frequency', _TABLE) - 1.0).max()), _ROUND_OFF)
        checks.add('solid_quiet', not _warnings(results_by_name['solid']), _warnings(results_by_name['solid']))
        for column, expected in zip(('fills_above', 'empties_below'), _limits(_HOLE)):
            values = _column(results_by_name['solid'], column, _HOLES)
            checks.add_error(f'solid_{column}', float(np.abs(values / expected - 1.0).max())
                             if len(values) == 2 else np.inf, 3e-3)
    stairs = _warnings(results_by_name['stairs'])
    checks.add('stairs_warn', 'walls are steps' in stairs, stairs)
    checks.add('stairs_area_warned', 'lies off the drawn one' in stairs, stairs)

    plate = [_rectangle('lower', _RIM, _GAP, _GAP + _THICK), _rectangle('narrow', _SMALL, _GAP, _GAP + _THICK)]
    for name, text, settings, extra in (
            ('drawn_table', "set hole_filling to 'automatic'", {'hole_filling': 'drawn'}, FeatureSpec('more', 'hole_table')),
            ('no_tension', 'needs surface_tension', {'surface_tension': False}, None),
            ('flat_walls', 'needs surface_tension', {'wall_curvature': False}, None),
            ('removing_shift', 'starts with every hole full', {'helium_history': 'removing'},
             FeatureSpec('shift', 'mode_nonlinearity'))):
        found = _model_errors(_stack(name, plate, ('lower',), study=StudySpec(type='eigenfrequency'),
                                     features=[extra] if extra else [], fills=28, **settings))
        checks.add(name, text in found, found)
    return checks.result()


# ---- superfluid_film_holes_light: the disk of superfluid_film_filled_light with a narrower hole, found full, against
# the drawn one
def _light_run(material, history=None):
    from .selftests_dose import _NARROW
    spec = _light_model(material, _NARROW)
    if history:
        film = spec.physics[1]
        film.settings.update({**_AUTOMATIC, 'helium_history': history})
        film.features = [feature for feature in film.features if feature.type != 'filled_volume']
        film.features.append(FeatureSpec(_HOLES, 'hole_table'))
    return spec


def _light_specs():
    return {'drawn': _light_run('helium_4'), 'removing': _light_run('helium_4', 'removing'),
            'adding': _light_run('helium_4', 'adding'), 'painted_empty': _light_run('vacuum', 'adding'),
            'pushed': _pushed_model()}


def _pushed_model():
    """A film of 5.7 nm by fills of gas, the hole stays open (up to 5.86 nm, selftests_dose), in strong light."""
    from .selftests_dose import _AROUND, _CELL as cell
    spec = _light_run('vacuum', 'adding')
    spec.physics[1].settings.update({**cell, 'fills': _AROUND[0]})
    next(feature for feature in spec.physics[1].features if feature.name == _PUSH).params['photon_number'] = 4e5
    spec.study.settings['n_mechanical_modes'] = 1
    return spec


def _two_faces(eps_helium):
    """Optical samples of two faces with the same field."""
    from .optics import SurfaceOpticalSamples
    ones, index = np.ones((2, 1)), np.arange(2)
    return SurfaceOpticalSamples(
        mesh=None, mesh_kind=TRIANGLE_MESH, facets=index, elements=index, reference=np.array([0.5]), points=None,
        normals=None, weights=ones, tangential=np.stack([ones, ones], axis=-1), normal=ones, eps_helium=eps_helium,
        eps_ambient=1.0, omega=1.0, energy=1.0, q_factor=math.inf, azimuthal_order=1)


def _check_light(results_by_name):
    from .optomechanics import FACE_ERROR, _face_error
    checks = SubChecks()
    drawn = results_by_name['drawn']
    for history in ('removing', 'adding'):
        found = results_by_name[history]
        for name, table in (('frequency', _COUPLING), ('g0', _COUPLING), ('optical_shift', _PUSH)):
            value, expected = (_column(results, name, table) for results in (found, drawn))
            checks.add_error(f'{history}_{name}', float(np.abs(value - expected).max() / np.abs(expected).max()), 1e-8)
        checks.add_relative(f'{history}_filling_shift', *(results.result(_PHYSICS, _COUPLING)['filling_optical_shift']
                                                         for results in (found, drawn)), 1e-9)
        checks.add(f'{history}_quiet', 'the light was solved with' not in _warnings(found))
    # solved with an empty hole: told; the rates are off by less than the warning would begin with
    empty = results_by_name['painted_empty']
    notes = empty.result(_PHYSICS, _COUPLING)['notes']
    checks.add('painted_empty_told', any('empty space there' in text for text in notes), notes)
    checks.add('painted_empty_quiet', 'is off by up to' not in _warnings(empty), _warnings(empty))
    for name, table in (('g0', _COUPLING), ('optical_shift', _PUSH)):
        value, expected = (_column(results, name, table) for results in (empty, drawn))
        checks.add_error(f'painted_empty_{name}', float(np.abs(value - expected).max() / np.abs(expected).max()),
                         FACE_ERROR)
    pushed = results_by_name['pushed']
    checks.add('light_fills', _column(pushed, 'full', _HOLES).tolist() == [1.0]
               and 'the light changes the state of 1 hole(s)' in _warnings(pushed), _warnings(pushed))
    # equal pulls on two faces, the second an unknown surface of helium: half of eps_h - 1; none without motion there
    share = _face_error(_two_faces(1.06), np.array([[[1.0], [1.0]], [[1.0], [0.0]]]), np.array([False, True]))
    checks.add_error('face_error', float(np.abs(share - [0.03, 0.0]).max()), 1e-14, found=share.tolist())
    return checks.result()


# ---- superfluid_film_hole_shapes (no runs): holes in 3D that are not round
_ELLIPSE, _SQUARE = np.array([110e-9, 50e-9]), np.array([100e-9, 100e-9])


def _check_shapes(results_by_name):
    checks = SubChecks()

    def states(film, thicknesses):
        """1 full, 0 open, else the text of the error, per film [nm]; all with one solver."""
        found = []
        for thickness in thicknesses:
            film.filling = _pressure(thickness * _NM)
            film.invalidate()
            try:
                film.step()
                found.append(int(film.holes.full.sum()))
            except ValueError as error:
                found.append(str(error))
        return found
    # narrow ellipse: its ends (radius b^2 / a = 23 nm) hold no film above some 3 nm, its free surfaces retreat below
    # d = (alpha A / (0.9 s P))^(1/3), P after Ramanujan: between the two there is no state, by any way there
    long, short = _ELLIPSE
    share = 3.0 * ((long - short) / (long + short)) ** 2
    perimeter = math.pi * (long + short) * (1.0 + share / (10.0 + math.sqrt(4.0 - share)))
    empties = _flat(-0.9 * _S * perimeter / (math.pi * long * short))
    middle = 0.5 * (3.1 + empties / _NM)
    for history in ('adding', 'removing'):
        film = _mirrored_plate((), count=0, filling=_pressure(2.6 * _NM), setting=_automatic(history), axes=_ELLIPSE)
        opened, text, full, again = states(film, (2.6, middle, 1.02 * empties / _NM, 2.6))
        checks.add(f'ellipse_{history}_states', (opened, full, again) == (0, 1, 0), [opened, full, again])
        checks.add(f'ellipse_{history}_told', f'to {empties / _NM:.3g} nm on flat faces' in str(text)
                   and 'narrow ends' in str(text), text)
        row, = film.holes.table(film)
        checks.add_relative(f'ellipse_{history}_empties', row['empties_below'], empties, 1e-3)

    # square: helium gathers in its corners, which the law of the film does not know, until a round gas column of the
    # half side is left: the limits of a round hole of 100 nm for filling, of 2 A / P = 100 nm for emptying
    fills, empties = _limits(_SQUARE[0])
    for history, expected in (('adding', (0, 0, 1)), ('removing', (0, 1, 1))):
        film = _mirrored_plate((), 'square', count=0, filling=_pressure(5.0 * _NM), setting=_automatic(history),
                               axes=_SQUARE)
        found = states(film, (0.98 * empties / _NM, 0.98 * fills / _NM, 1.02 * fills / _NM))
        checks.add(f'square_{history}_states', tuple(found) == expected, found)
        row, = film.holes.table(film)
        checks.add_relative(f'square_{history}_fills', row['fills_above'], fills, 2e-3)
        checks.add_relative(f'square_{history}_empties', row['empties_below'], empties, 1e-9)
    return checks.result()


# ---- superfluid_film_holes_solid: a quarter of a slab of 200 nm across a closed box (selftests_optomechanics_3d) with two
# round holes on its mirror planes, films by fills of gas, light of the box. Films on flat faces at which the holes fill:
# s h'' + s / (R - h) + alpha / h^3 = |mu| along the wall, joined to the film on the face with the force of convex_edges
# at the edge between them, solved apart from this package (1D elements of 0.5 nm): 4.093 nm at R = 70 nm, 5.201 nm at
# 100 nm (without that force 4.033 and 4.769 nm)
_BORES, _CLOSES = {'narrow': (0.25e-6, 70e-9), 'wide': (0.5e-6, 100e-9)}, (4.093, 5.201)
_NEAR = (0.98 * _CLOSES[0], 1.02 * _CLOSES[0], 0.98 * _CLOSES[1], 1.02 * _CLOSES[1])      # [nm]


def _solid_model(thickness, light=True, drawn=()):
    """drawn: the holes that are full, drawn; else the film finds them."""
    from .selftests_dose import _CELL as cell, _WARMTH, _fills_for
    from .selftests_optomechanics import _slab_model
    spec = _slab_model(True)
    box, film, slab = spec.physics[0], spec.physics[1], spec.geometry[0].params
    spec.domain.size_y = slab['y1'] = 0.5 * slab['y1']
    box.settings['bc_y_hi'] = 'antisymmetric'                                  # E_y, across the plane, is even
    ends = {'z0': slab['z0'], 'z1': slab['z1']}
    spec.geometry += [GeometrySpec(name, 'circle', {'cx': x, 'cy': slab['y1'], 'r': radius, **ends})
                      for name, (x, radius) in _BORES.items()]
    if drawn:
        spec.materials.append(MaterialSpec('vacuum', selection=list(_BORES)))
    else:
        spec.geometry.append(GeometrySpec('crystal', 'difference', {'base': 'slab', 'subtract': list(_BORES)}))
        spec.materials[0].selection = ['crystal']
    spec.meshes[0] = MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='nonuniform', dx=100 * _NM, max_ratio=1.6,
                              mesher='gmsh', geometry_order=2,
                              refinements=[RefinementSpec(name, 45 * _NM) for name in _BORES])
    film.settings.update({**cell, 'fills': _fills_for(thickness * _NM, _WARMTH),
                          'hole_filling': 'drawn' if drawn else 'automatic'})
    film.features = [_film('slab' if drawn else 'crystal'), _fill(*drawn) if drawn else FeatureSpec(_HOLES, 'hole_table')]
    if not light:
        spec.physics.remove(box)
        spec.study = StudySpec(type=STATIONARY_STUDY)
        return spec
    given = {'optical_physics': box.name, 'optical_mode': 1}
    film.features += [FeatureSpec(_COUPLING, 'optomechanical_coupling', params=given),
                      FeatureSpec(_PUSH, 'optical_deformation', params={**given, 'drive': 'photon_number',
                                                                       'photon_number': 10.0})]
    spec.study.settings['n_mechanical_modes'] = 2
    return spec


def _solid_specs():
    from ...fem.gmsh_io import find_gmsh
    if find_gmsh() is None:
        return {}
    from .selftests_dose import _WARMTH, _fills_for
    films = _solid_model(_NEAR[0], light=False)
    fills = [_fills_for(thickness * _NM, _WARMTH) for thickness in _NEAR]
    films.physics[0].settings['fills'] = 'n_fills'
    films.parameters = [ParameterSpec('n_fills', fills[0])]
    films.study.sweep = SweepSpec('n_fills', fills)
    films.derived_values = [DerivedValueSpec(name, f'{_PHYSICS}_{name}') for name in ('holes_full', 'bulk_volume')]
    return {'films': films, 'found': _solid_model(_NEAR[2]), 'drawn': _solid_model(_NEAR[2], drawn=('narrow',))}


def _check_solid(results_by_name):
    checks = SubChecks()
    if not results_by_name:
        checks.add('gmsh', True, 'no gmsh: nothing run')
        return checks.result()
    values = results_by_name['films'].summary()['sweep']['derived']
    checks.add('films_states', values['holes_full'] == [0.0, 1.0, 1.0, 2.0], values['holes_full'])
    halves = [0.5 * math.pi * 70e-9 ** 2 * 200e-9, 0.25 * math.pi * 100e-9 ** 2 * 200e-9]
    checks.add_error('films_helium', float(np.abs(np.array(values['bulk_volume']) / halves[0] - np.array(
        [0.0, halves[0], halves[0], sum(halves)]) / halves[0]).max()), 1e-3)
    for column, *expected in zip(('fills_above', 'empties_below'), _limits(70e-9), _limits(100e-9)):
        found = _column(results_by_name['films'], column, _HOLES)
        checks.add_error(f'films_{column}', float(np.abs(found / expected - 1.0).max()), 1e-2, value=found.tolist())
    found, drawn = results_by_name['found'], results_by_name['drawn']
    checks.add('light_states', _column(found, 'full', _HOLES).tolist() == [1.0, 0.0])
    for name in ('frequency', 'effective_mass', 'g0', 'optical_shift'):
        value, expected = (_column(results, name, _PUSH if name == 'optical_shift' else _COUPLING)
                           for results in (found, drawn))
        checks.add_error(f'light_{name}', float(np.abs(np.abs(value) - np.abs(expected)).max()
                                                / np.abs(expected).max()), 1e-8)
    for name in ('helium_optical_shift', 'filling_optical_shift'):
        checks.add_relative(f'light_{name}', *(results.result(_PHYSICS, _COUPLING)[name] for results in (found, drawn)), 1e-9)
    return checks.result()


AUTO_FILLING_CASES = (
    SelfTestCase(
        'superfluid_film_hole_states', 'Superfluid film: a hole that fills and empties by itself',
        'Hole of 100 nm under gas pressures around its limits: open or full by the way there (helium added or removed) as the '
        'limits of a long hole say, thickness and frequencies those of the same state drawn, the same numbers in any order; '
        'snapshots across states, all the helium in one volume, features that filled holes refuse, and in 3D holes cut by '
        'mirror planes, two in one plate and holes closed at one end.', no_runs, _check_states),
    SelfTestCase(
        'superfluid_film_hole_shapes', 'Superfluid film: holes that are not round',
        'A narrow elliptic hole has a range of films in which it is neither open nor full: the error names it, and the solver '
        'goes on at other amounts of helium; a square hole fills as the round hole that fits in it, though its flat walls '
        'have no bend, and empties at 2 A / P.', no_runs, _check_shapes),
    SelfTestCase(
        'superfluid_film_holes_found', 'Superfluid film: the holes of a drawing',
        'Two plates with holes of 60 and 100 nm that fill at different fills of gas: holes cut by differences, painted empty and '
        'drawn full give one state, also in an array, for a groove around the rim, when they share one volume and for round '
        'holes in a 3D slab (gmsh); warnings for places that cannot fill and for holes whose outline is not in the mesh, and refused settings.',
        _found_specs, _check_found),
    SelfTestCase(
        'superfluid_film_holes_light', 'Superfluid film: light and holes that fill by themselves',
        'Couplings, optical shift and push of the light on a disk whose hole is found full, helium added or removed, '
        'against the drawn filled volume; a hole that was empty space to the light: told, rates still good to 2 %, and '
        'the size of that error on two faces; an open hole that strong light fills: told.', _light_specs, _check_light, heavy=True),
    SelfTestCase(
        'superfluid_film_holes_solid', 'Superfluid film: two holes of a slab that fill one after the other (3D)',
        'A quarter of a slab with holes of 70 and 100 nm on its mirror planes (gmsh), films by fills of gas: each hole fills '
        'within 2 % of the film that an own model of wall and face gives; between the two the couplings, the optical shift '
        'and the push of the light are those of the state drawn.', _solid_specs, _check_solid, heavy=True, backends=('cpu',)),
)
