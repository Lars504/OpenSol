"""Self-test of the rates behind the drift_diffusion geiger_mode (geiger.py) on host systems, no model run; the trigger
probabilities, dark counts and the breakdown voltage have an analytic example. Registered by
definition._selftest_cases."""
import numpy as np

from ...model.schema import SelfTestCase
from .selftests_noise import _heterojunctions
from .selftests_statistics import _scaled


def _check_rates(results_by_name):
    """See the case description."""
    from .carrier_models import CHYNOWETH
    from .geiger import GeigerMode, _Balance
    errors, tolerances = {}, {}
    for name, system in _heterojunctions(tunneling=True).items():
        elements = system.n_cells if name in ('cells', 'thermionic', 'schottky') else system.mesh.n_elements
        system.contact_voltages[1] = 0.2
        system.generation = np.where(system.semiconductor & ~system.contact_cells, 1e30, 0.0)
        system.solve()
        mode = GeigerMode(np.ones(elements, dtype=bool), CHYNOWETH, (1e6, 1.0, 1e6, 1.0))
        balance = _Balance(system, system._state, mode)
        lo, hi, cells = system.face_lo, system.face_hi, system.n_cells
        for carrier, label in enumerate(('electrons', 'holes')):
            density = system._state[:, 1 + carrier] * system.scale
            forward, backward = balance.hops[carrier]
            flow = forward * density[lo] - backward * density[hi]
            terms = [-np.bincount(lo, flow, cells) + np.bincount(hi, flow, cells), balance.light,
                     *balance.dark.values(), -balance.losses[carrier] * density]
            free = balance.free[:, carrier]
            # the net flow of a cell holds the round-off of its hops (1e-13)
            hops = forward * density[lo] + backward * density[hi]
            hops = np.bincount(lo, hops, cells) + np.bincount(hi, hops, cells)
            gross = np.sum(np.abs(terms), axis=0) + 1e-6 * hops
            errors[f'{name}_{label}'] = float(np.max((np.abs(np.sum(terms, axis=0)) / gross)[free]))
            tolerances[f'{name}_{label}'] = 1e-7
        origins = {origin for origin, rate in balance.dark.items() if np.max(rate) > 0.0}
        expected = {'thermal', 'surface'} | (set() if name in ('thermionic', 'schottky') else {'tunneling'})
        errors[f'{name}_origins'] = 0.0 if origins == expected else 1.0
        tolerances[f'{name}_origins'] = 0.5
    system.set_impact_ionization(np.ones(elements, dtype=bool), CHYNOWETH, (1e6, 1.0, 1e6, 1.0))
    try:   # refused before anything is solved
        mode.start(system)
        errors['refuses_impact_ionization'] = 1.0
    except ValueError as error:
        errors['refuses_impact_ionization'] = 0.0 if 'impact_ionization' in str(error) else 1.0
    tolerances['refuses_impact_ionization'] = 0.5
    return _scaled(errors, tolerances)


GEIGER_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_geiger_rates',
        label='Drift-diffusion: rates of the avalanche probabilities',
        description=('Small biased and lit heterojunctions (cells, thermionic and Schottky faces, triangles, '
                     'tetrahedra; Boltzmann, and Fermi-Dirac with incomplete ionisation; bulk and surface '
                     'recombination, traps, band-to-band tunnelling): with the hop rates, loss rates and dark '
                     'generation of geiger_mode the converged densities balance at every site (1e-7 of its '
                     'gross rates, plus round-off). geiger_mode beside impact_ionization is refused. The largest '
                     'error over its own tolerance, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_rates),
)
