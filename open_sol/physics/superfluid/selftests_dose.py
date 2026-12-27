"""Self-tests of films given as fills of gas inside the other features: the optical shift by all the helium at rest over
a sweep of the fills (film against a layered cavity, a hole that fills against light solved with it full), and the
waves with evaporation, a run in time and a moving vortex on such a film."""
# Slab of selftests_optomechanics_3d (perfectly conducting box, E_y = sin(k_t x) f(z), k_t = pi / a) with a layer h of
# helium on its top: f'' = -(eps k0^2 - k_t^2) f through the layers, f = 0 at both walls. The root k0 is solved, not
# expanded; the model gives the slope at h = 0 times h, the film never being in its light. Here k0 ~ k_t, so f falls
# linearly to 0 over the gap g = 0.2 um above the slab: int_0^h (1 - z / g)^2 dz = h (1 - h / g + ..), and the first
# order is h / g too large (1.5 % at 3 nm). h is that of the cell: fills m_1 = rho A h + gas (selftests_cell).
import functools
import math

import numpy as np

from ...core.constants import C0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import ParameterSpec, SweepSpec
from . import selftests_nonlinear, selftests_thermal, selftests_vortices
from .selftests import _ALPHA, _GRAVITY, _PHYSICS, _RHO, _column
from .selftests_cell import _AREA, _HEIGHT, _TYPED_AREA, _fill, _gas, _with_scalars
from .selftests_filled import _COUPLING, _PUSH, _light_model
from .selftests_optomechanics import _TOLERANCE_3D, _slab_model

_CELL = {**_TYPED_AREA, 'surface_tension': True}
_SHIFT, _LONGER = 'helium_optical_shift', 'helium_wavelength_shift'


def _fills_for(thickness, temperature) -> float:
    """Fills that give `thickness` [m] on a sample with alpha = _ALPHA and on all walls of the cell."""
    potential = _GRAVITY * _HEIGHT - _ALPHA / thickness ** 3
    return (_RHO * _AREA * thickness + _gas(potential, temperature)) / _fill()


def _swept(spec, fills, *names):
    """The model with its helium given by the parameter n_fills, swept; names: scalars of the film as derived values."""
    spec.physics[-1].settings.update({**_CELL, 'fills': 'n_fills'})
    spec.parameters = [ParameterSpec('n_fills', fills[0])]
    spec.study.sweep = SweepSpec('n_fills', list(fills))
    return _with_scalars(spec, *names)


def _swept_values(results) -> dict:
    return {name: np.array(values, dtype=np.float64) for name, values in results.summary()['sweep']['derived'].items()}


# ---- superfluid_film_dose_light
_THIN = (3e-9, 6e-9)                       # [m] on the slab
# hole of 110 nm, fills, 5.70 and 6.60 nm: s h'' + s / (R - h) + alpha / h^3 = alpha / d^3 along wall and face (s =
# sigma / rho) with the force of convex_edges at the edge between them has a stable film up to d = 5.86 nm, 39.0 fills.
# A hole of 150 nm would stay open at any d: the surface hangs between its two edges (catenoid)
_NARROW, _AROUND = 110e-9, (38.0, 44.0)
_WARMTH = 0.5                              # [K] of selftests._TYPED


def _light_specs():
    slab = _slab_model(True)
    slab.physics[-1].features[-1].params.pop('helium_permittivity')
    hole, painted = _light_model('vacuum', _NARROW), _light_model('helium_4', _NARROW)
    for spec in (hole, painted):
        film = spec.physics[-1]
        film.features = [feature for feature in film.features
                         if feature.type != 'filled_volume' and feature.name != _PUSH]
        film.settings['hole_filling'] = 'automatic'
        spec.study.settings['n_mechanical_modes'] = 1
    painted.physics[-1].settings.update({**_CELL, 'fills': _AROUND[1]})
    return {'slab': _swept(slab, [_fills_for(h, _WARMTH) for h in _THIN], _SHIFT, _LONGER),
            'hole': _swept(hole, _AROUND, _SHIFT, _LONGER, 'filling_optical_shift', 'holes_full'), 'painted': painted}


@functools.lru_cache(maxsize=None)
def _layered(thickness, eps_helium) -> float:
    """k0 [1/m] of the box with slab and helium layer (header), near the root without helium."""
    from scipy.optimize import brentq
    from ..mechanics.selftests_optomechanics_3d import _BOX, _EPS, _SLAB, _reference
    width, _, height = _BOX
    layers = ((_SLAB[0], 1.0), (_SLAB[1] - _SLAB[0], _EPS), (thickness, eps_helium),
              (height - _SLAB[1] - thickness, 1.0))

    def far_wall(k0):
        """f there for f = 0, f' = 1 / m at the first wall."""
        f, slope = 0.0, 1.0
        for depth, eps in layers:
            k = np.sqrt(complex(eps * k0 ** 2 - (math.pi / width) ** 2))
            cosine, sine = np.cos(k * depth), np.sin(k * depth)
            f, slope = cosine * f + sine / k * slope, cosine * slope - k * sine * f
        return complex(f).real
    bare = 2.0 * math.pi / _reference(width, height)[0]
    return brentq(far_wall, 0.98 * bare, 1.005 * bare, xtol=1e-9, rtol=1e-14)


def _check_light(results_by_name):
    from ..mechanics.selftests_optomechanics_3d import _BOX, _SLAB, _reference
    checks, gap = SubChecks(), _BOX[2] - _SLAB[1]
    checks.add_relative('layered_cavity', 2.0 * math.pi / _layered(0.0, 1.0), _reference(_BOX[0], _BOX[2])[0], 1e-9)
    slab = _swept_values(results_by_name['slab'])
    eps = results_by_name['slab'].result(_PHYSICS, _COUPLING)['helium_permittivity']
    bare = _layered(0.0, eps)
    for index, thickness in enumerate(_THIN):
        with_film = _layered(thickness, eps)
        checks.add_relative(f'film_{index}_thickness', slab['mean_thickness'][index], thickness, 1e-6)
        for name, solved in ((_SHIFT, C0 * (with_film - bare) / (2.0 * math.pi)),
                             (_LONGER, 2.0 * math.pi * (1.0 / with_film - 1.0 / bare))):
            found = slab[name][index]
            checks.add_error(f'film_{index}_{name}', abs(found / solved - 1.0 - thickness / gap), _TOLERANCE_3D,
                             value=found, solved=solved)
    checks.add_relative('twice_the_film', slab[_SHIFT][1], 2.0 * slab[_SHIFT][0], 1e-6)

    hole, painted = _swept_values(results_by_name['hole']), results_by_name['painted'].result(_PHYSICS, _COUPLING)
    checks.add('hole_fills', hole['holes_full'].tolist() == [0.0, 1.0], hole['holes_full'].tolist())
    full = results_by_name['hole'].result(_PHYSICS, _COUPLING)
    by_hole = painted['optical_frequency'] - full['optical_frequency']
    film = 0.5 * (full['film_optical_shift'] + painted['film_optical_shift'])
    # first order good to eps_h - 1 = 6 % of the hole, which is 8 % of the whole shift
    checks.add_relative('full_hole', hole[_SHIFT][1], by_hole + film, 5e-3, by_hole=by_hole)
    checks.add_relative('painted_full', painted[_SHIFT], by_hole + film, 5e-3)
    checks.add_error('open_hole', abs(hole['filling_optical_shift'][0]), 0.0)
    checks.add('told', any('empty space there' in text for text in full['notes']), full['notes'])
    return checks.result()


# ---- superfluid_film_dose_runs: films of 10 nm by dose in the models of other self-tests, against their closed forms
def _dosed(spec, temperature):
    film = spec.physics[0]
    film.settings.pop('mean_thickness', None)
    film.settings.update({**_CELL, 'fills': _fills_for(selftests_thermal._THICKNESS, temperature)})
    return spec


def _run_specs():
    warm = selftests_thermal._model_specs()['modes']
    still = selftests_vortices._flow_specs()['disk']
    return {'warm': _dosed(warm, selftests_thermal._TEMPERATURE),
            'in_time': _dosed(selftests_nonlinear._time_specs()['small'], _WARMTH), 'vortex': _dosed(still, _WARMTH)}


def _check_runs(results_by_name):
    checks = SubChecks()
    k = selftests_thermal._wavenumber(1)
    coefficients = selftests_thermal._coefficients(**selftests_thermal._LOSSES['all'])
    warm, liquid = results_by_name['warm'], selftests_thermal._tabled()      # of its 'modes': no typed specific heat
    omega, _ = selftests_thermal._wave(k, coefficients, liquid)
    checks.add_relative('warm_frequency', _column(warm, 'frequency', 'losses')[0], omega.real / (2.0 * math.pi),
                        selftests_thermal._TOLERANCE)
    for name, value in selftests_thermal._budget(k, coefficients, liquid).items():
        checks.add_relative(f'warm_{name}', _column(warm, name, 'losses')[0], value, 1e-4)
    for name, check in (('in_time', selftests_nonlinear._check_small), ('vortex', selftests_vortices._check_disk)):
        check(checks, results_by_name[name])
    return checks.result()


DOSE_CASES = (
    SelfTestCase(
        'superfluid_film_dose_light', 'Superfluid film: optical shift by the helium of a sweep of fills',
        'Slab across a closed box, films of 3 and 6 nm by fills of gas: helium_optical_shift and '
        'helium_wavelength_shift against the layered cavity solved with a helium layer, the first order h / 0.2 um too '
        'large, twice the film twice the shift; a disk whose hole fills between two fills, empty space to the light, '
        'against the light solved with helium in it.', _light_specs, _check_light),
    SelfTestCase(
        'superfluid_film_dose_runs', 'Superfluid film: fills of gas with evaporation, a run in time and a vortex',
        'Films of 10 nm given as fills of gas in three models of other self-tests, against their closed forms: a wave '
        'damped by evaporation and heat (loss budget), a small standing wave in time, and the path and energy of a '
        'moving vortex on a disk.', _run_specs, _check_runs),
)
