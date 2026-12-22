"""Self-tests of the library semiconductors of active photonic chips (germanium, in53_ga47_as, ingaasp_*,
indium_phosphide) and gallium_arsenide: no run for the data (absorption, index formula, intrinsic densities, band
offsets), one host 1D p-i-n bar per absorber for the photocurrent from library data alone. Registered by
definition._selftest_cases."""
import math

import numpy as np

from ...core.constants import C0, ELEMENTARY_CHARGE, EPS0, HBAR, K_B
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks

_TEMPERATURE = 300.0
_VT = K_B * _TEMPERATURE / ELEMENTARY_CHARGE
_WAVELENGTH = 1.55e-6
_ABSORBERS = ('germanium', 'in53_ga47_as')
_ALLOYS = ('in53_ga47_as', 'ingaasp_gap_1100nm', 'ingaasp_gap_1300nm')
# literature absorption at 1.55 um [1/m], (lowest, highest) of the sources named in the material files: germanium bulk
# handbook 460 1/cm to tensile-strained films (~5000 1/cm), in53_ga47_as 5700-8000 1/cm
_ABSORPTION_RANGE = {'germanium': (4.6e4, 5.0e5), 'in53_ga47_as': (5.7e5, 8.0e5)}
# measured InGaAsP / InP indices at 1.55 um by arsenic fraction (Bernard et al., J. Opt. Soc. Am. B 35, C25 (2018))
_MEASURED_INDEX = {0.55: 3.391, 0.70: 3.4445}
_INDEX_TOLERANCE = 0.035        # absolute: the scatter of measured indices about the formula
_INP_INDEX_TOLERANCE = 0.01     # absolute: the formula at y = 0 against the entry's Pettit-Turner formula
# n_i stored against sqrt(N_c N_v) exp(-E_g / 2 kT); in53_ga47_as: 10 meV of gap spread between sources is 21 % of n_i;
# gallium_arsenide: the database's rounded n_i lies 7 % (2 meV of gap) below its own band data
_INTRINSIC_TOLERANCE = {'in53_ga47_as': 0.3, 'gallium_arsenide': 0.1}
_INTRINSIC_DEFAULT_TOLERANCE = 0.05
_CONDUCTION_SHARE, _SHARE_TOLERANCE = 0.39, 1e-3   # Forrest 1984; the entries round to 1e-4 eV

# p-i-n bar: 102 cells of 10 nm, the end cells p+ / n+ under the contacts, 1 um undoped absorber between
_CELLS, _DX, _HEIGHT = 102, 1e-8, 1e-6
_DOPING = 1e24
_REVERSE_BIAS = 2.0
_LIFETIME = 1e-6
_INTENSITY = 1e3                 # [W/m^2]: low injection (space charge of the photocarriers negligible)


def _label():
    return 'library photodiode selftest'


def _electrical(name):
    from ...materials import REGISTRY
    return REGISTRY[name].electrical


def _absorption(name):
    """alpha = 2 k omega / c0 [1/m] of the entry's optical dict (eps_r, sigma_e) at 1.55 um."""
    from ...materials import REGISTRY
    optical = REGISTRY[name].optical
    omega = 2.0 * math.pi * C0 / _WAVELENGTH
    index = np.sqrt(complex(optical['eps_r'], -optical['sigma_e'] / (omega * EPS0)))   # n - j k
    return -2.0 * index.imag * omega / C0


def _check_data(results_by_name):
    """The library data against each other and against the literature values above (no run)."""
    from ...materials import REGISTRY
    from ...materials.index_formulas import broberg_ingaasp, ingaasp_arsenic_fraction, ingaasp_gap
    from .carrier_models import BAND_EDGE_ARRAYS, DENSITY_OF_STATES_ARRAYS, IONIZATION_ENERGY_ARRAYS
    checks = SubChecks()

    for name in _ABSORBERS:
        alpha = _absorption(name)
        k = REGISTRY[name].nk_table.index(_WAVELENGTH)[1]
        checks.add_relative(f'{name}_absorption_of_table', alpha, 4.0 * math.pi * k / _WAVELENGTH, 1e-4)
        low, high = _ABSORPTION_RANGE[name]
        checks.add(f'{name}_absorption_in_literature_range', low <= alpha <= high, alpha, range=[low, high])
        checks.add_raises(f'{name}_table_refuses_outside', lambda table=REGISTRY[name].nk_table: table.index(3e-6))

    for y, measured in _MEASURED_INDEX.items():
        index = broberg_ingaasp(y).index(_WAVELENGTH)
        checks.add_error(f'ingaasp_index_y{y:g}', abs(index - measured), _INDEX_TOLERANCE, value=index,
                         expected=measured)
    inp = math.sqrt(REGISTRY['indium_phosphide'].optical['eps_r'])
    checks.add_error('ingaasp_index_of_inp', abs(broberg_ingaasp(0.0).index(_WAVELENGTH) - inp), _INP_INDEX_TOLERANCE)
    checks.add_raises('composition_refused', lambda: broberg_ingaasp(1.01))
    checks.add_raises('absorbing_range_refused', lambda: broberg_ingaasp(1.0).index(_WAVELENGTH))
    checks.add_raises('gap_wavelength_refused', lambda: ingaasp_arsenic_fraction(1.8e-6))
    checks.add_relative('gap_wavelength_inverse', ingaasp_gap(ingaasp_arsenic_fraction(1.3e-6)) * ELEMENTARY_CHARGE,
                        2.0 * math.pi * HBAR * C0 / 1.3e-6, 1e-6)

    needed = (('eps_dc', 'n_intrinsic', 'mobility_n', 'mobility_p', 'radiative_recombination')
              + DENSITY_OF_STATES_ARRAYS + BAND_EDGE_ARRAYS + IONIZATION_ENERGY_ARRAYS)
    substrate = _electrical('indium_phosphide')
    for name in ('germanium', 'indium_phosphide', 'gallium_arsenide') + _ALLOYS:
        data = _electrical(name)
        missing = [item for item in needed if not data.get(item, 0.0) > 0.0]
        checks.add(f'{name}_complete', not missing, missing=missing)
        if missing:
            continue
        intrinsic = (math.sqrt(data['dos_conduction'] * data['dos_valence'])
                     * math.exp(-data['band_gap'] / (2.0 * _VT)))
        checks.add_relative(f'{name}_intrinsic_density', intrinsic, data['n_intrinsic'],
                            _INTRINSIC_TOLERANCE.get(name, _INTRINSIC_DEFAULT_TOLERANCE))
        if name in _ALLOYS:
            share = ((data['electron_affinity'] - substrate['electron_affinity'])
                     / (substrate['band_gap'] - data['band_gap']))
            checks.add_error(f'{name}_conduction_band_share', abs(share - _CONDUCTION_SHARE), _SHARE_TOLERANCE,
                             value=share, expected=_CONDUCTION_SHARE)
    return checks.result()


def _photodiode_bar(name):
    """(system, materials, generation) of the p-i-n bar of library material `name` (band_edges, Boltzmann): anode on
    cell 0, cathode on the last cell; generation = alpha I / (hbar omega), alpha from the entry's eps_r and sigma_e."""
    from ...solvers.sparse_direct import SparseDirectSolver
    from .carrier_models import BAND_EDGES, CarrierModels
    from .drift_diffusion import DriftDiffusionSystem
    system = DriftDiffusionSystem(np.full(_CELLS, _DX), np.full(1, _HEIGHT), label=_label, tolerance=1e-10,
                                  linear_solver=SparseDirectSolver(back_end='scipy_splu', backend='cpu'))
    system.set_carrier_models(CarrierModels(band_model=BAND_EDGES))
    donors, acceptors = np.zeros(_CELLS), np.zeros(_CELLS)
    acceptors[0], donors[-1] = _DOPING, _DOPING
    system.add_doping(donors, acceptors)
    for contact, cell in (('anode', 0), ('cathode', _CELLS - 1)):
        mask = np.zeros(_CELLS, dtype=bool)
        mask[cell] = True
        system.add_contact(contact, mask, 0.0)
    data = _electrical(name)
    values = {'eps_dc_xx': data['eps_dc'], 'eps_dc_yy': data['eps_dc'], 'lifetime_n': _LIFETIME,
              'lifetime_p': _LIFETIME}
    for item in ('n_intrinsic', 'mobility_n', 'mobility_p', 'radiative_recombination', 'dos_conduction',
                 'dos_valence', 'band_gap', 'electron_affinity'):
        values[item] = data[item]
    materials = {item: np.full(_CELLS, value) for item, value in values.items()}
    rate = _absorption(name) * _INTENSITY / (HBAR * 2.0 * math.pi * C0 / _WAVELENGTH)
    return system, materials, np.full(_CELLS, rate)


def _check_photodiode(results_by_name):
    """Collection efficiency (I_light - I_dark) / (q G L h) of the reverse biased bar: at least the drift-diffusion
    value coth(v / 2) - 2 / v, v = (V + V_bi) / V_T, of a uniform field between ideal sinks (Sokel and Hughes, J. Appl.
    Phys. 53, 7414 (1982); the doped contacts here only repel the wrong carriers), at most 1."""
    checks = SubChecks()
    for name in _ABSORBERS:
        system, materials, generation = _photodiode_bar(name)
        system.contact_voltages[1] = _REVERSE_BIAS
        currents = []
        for rate in (np.zeros(_CELLS), generation):
            system.set_inputs(materials, rate, _VT)
            system.solve()
            currents.append([sum(system.contact_currents(contact)) for contact in (0, 1)])
        dark, light = currents
        ideal = ELEMENTARY_CHARGE * generation[0] * (_CELLS - 2) * _DX * _HEIGHT   # contact cells generate nothing
        efficiency = abs(light[1] - dark[1]) / ideal
        intrinsic = (math.sqrt(materials['dos_conduction'][0] * materials['dos_valence'][0])
                     * math.exp(-materials['band_gap'][0] / (2.0 * _VT)))
        drop = _REVERSE_BIAS / _VT + 2.0 * math.log(_DOPING / intrinsic)
        lowest = 1.0 / math.tanh(drop / 2.0) - 2.0 / drop
        checks.add_bound(f'{name}_collection_at_least', efficiency, lowest - 1e-3, at_least=True)
        checks.add_bound(f'{name}_collection_at_most', efficiency, 1.0 + 1e-3)
        checks.add_error(f'{name}_current_continuity', abs(light[0] + light[1]) / ideal, 1e-4)
        checks.add(f'{name}_reverse_photocurrent', light[1] > dark[1] > 0.0, light[1], dark=dark[1], ideal=ideal)
    return checks.result()


LIBRARY_MATERIAL_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_library_photonic_materials',
        label='Library semiconductors of photonic chips: consistent data',
        description=('Library germanium, in53_ga47_as, ingaasp_gap_1100nm / _1300nm and indium_phosphide (no run): the '
                     'absorption at 1.55 um from eps_r and sigma_e against the n, k table (1e-4) and inside the range '
                     'of published values; the InGaAsP index formula against measured indices at y = 0.55 and 0.70 '
                     '(0.035) and at y = 0 against InP (0.01), refused outside 0 <= y <= 1 and above the gap; '
                     'n_intrinsic against sqrt(N_c N_v) exp(-E_g / 2 kT) (5 %; in53_ga47_as 30 %, the spread of its '
                     'published gap and n_i); 39 % of the gap difference to InP in the conduction band; every property '
                     'of the band_edges and incomplete ionisation models present. Tolerances reasoned, not yet '
                     'calibrated by a run.'),
        specs=lambda: {}, check=_check_data),
    SelfTestCase(
        name='semiconductor_library_photodiode_collection',
        label='Photodiode from library germanium / InGaAs: collected photocurrent',
        description=('A p-i-n bar (1 um undoped absorber in 100 cells of 10 nm between one p+ and one n+ contact cell, '
                     'band_edges) of library germanium and of in53_ga47_as at 2 V reverse bias with the uniform '
                     'generation alpha I / (hbar omega) of 1e3 W/m^2 at 1.55 um: (I_light - I_dark) / (q G L h) '
                     'between coth(v / 2) - 2 / v (uniform field, ideal sinks; about 0.98) and 1, equal and opposite '
                     'currents of the two contacts (1e-4) and the current sign. Tolerances reasoned, not yet '
                     'calibrated by a run.'),
        specs=lambda: {}, check=_check_photodiode),
)
