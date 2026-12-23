"""Self-test of the drift_diffusion noise analysis (noise.py) on host systems, no model run: thermal noise against the
admittance in equilibrium for every source, carrier statistics and mesh kind, and the 1/f noise of a biased bar. Shot,
trap and avalanche noise and the dopant spread have analytic examples. Registered by definition._selftest_cases."""
import numpy as np

from ...core.constants import ELEMENTARY_CHARGE
from ...model.schema import SelfTestCase
from .selftests_small_signal import _VT, _system
from .selftests_statistics import _scaled, _test_system, _triangle_test_system
from .selftests_surface_states import _add_surfaces

_PAIR_SOURCES = ('srh', 'trap_tunneling', 'radiative', 'auger', 'band_to_band', 'surface')


def _heterojunctions(tunneling=False):
    """{name: small heterojunction between two contacts in equilibrium, with surface recombination and traps};
    tunneling: 'cells' with band-to-band and trap-assisted tunnelling too."""
    from .carrier_models import BAND_EDGES, BOLTZMANN, FERMI_DIRAC, CarrierModels
    fermi, edges = CarrierModels(FERMI_DIRAC, True, BAND_EDGES), CarrierModels(BOLTZMANN, False, BAND_EDGES)
    systems = {
        'cells': _test_system(fermi, rows=2, second_contact=True, field_generation=tunneling,
                              trap_tunneling=tunneling),
        'thermionic': _test_system(fermi, thermionic=True, second_contact=True),
        'schottky': _test_system(edges, schottky=True, second_contact=True),
        'triangles': _triangle_test_system(CarrierModels(), second_contact=True),
        'tetrahedra': _triangle_test_system(fermi, tetrahedra=True, second_contact=True)}
    for system in systems.values():
        # |J| has no derivative at zero current: impact ionisation is not a linear system there
        system.impact_features = []
        system.generation = np.zeros(system.n_cells)
        system.tolerance = 1e-11
        _add_surfaces(system, system.n_cells if system.n_cells == 8 else system.mesh.n_elements)
        system.solve()
    return systems


def _junction(source):
    """A 60-cell pn junction longer than the diffusion length in equilibrium (n_i 1e20: its conductance is far above the
    round-off), all current passing through one pair `source`."""
    cells = 60
    everywhere, left = np.ones(cells, dtype=bool), np.arange(cells) < cells // 2
    system, materials = _system(np.full(cells, 1e-8), everywhere, tolerance=1e-11)
    materials['n_intrinsic'] = np.full(cells, 1e20)
    system.add_doping(np.where(left, 0.0, 1e22), np.where(left, 3e22, 0.0))
    system.add_contact('p', np.arange(cells) == 0, 0.0)
    system.add_contact('n', np.arange(cells) == cells - 1, 0.0)
    fast = source in ('srh', 'trap_tunneling')
    materials['lifetime_n'] = np.full(cells, 1e-12 if fast else 1.0)
    materials['lifetime_p'] = np.full(cells, 3e-12 if fast else 1.0)
    if source == 'trap_tunneling':
        system.set_trap_assisted_tunneling(everywhere, 0.01, 0.02)
    elif source == 'radiative':
        materials['radiative_recombination'] = np.full(cells, 1e-10)
    elif source == 'auger':
        system.set_auger(everywhere, 1e-32, 3e-32)
    elif source == 'band_to_band':
        system.set_band_to_band_tunneling(everywhere, 3e20, 1e6, 2.0)
    elif source == 'surface':
        system.add_surface_feature('surface_recombination', 'surface', everywhere, True,
                                   {'velocity_n': 1e6, 'velocity_p': 3e6, 'level': 0.01})
    system.set_inputs(materials, np.zeros(cells), _VT)
    system.solve()
    return system


def _equilibrium(system, frequency):
    """(relative error of S = 4 k T Re Y, of Y against the driven solve, shares of motion, pairs, traps)."""
    from .noise import MOTION, PAIRS, TRAPS
    from .small_signal import SmallSignalAnalysis
    analysis = SmallSignalAnalysis(system, [1.0, 0.0], [], noise_terminals=(0,))
    try:
        point = analysis.solve(frequency)
    finally:
        analysis.release()
    parts, admittance = point.noise.spectra[[MOTION, PAIRS, TRAPS], 0], complex(point.noise.admittance[0, 0])
    total = float(np.sum(parts))
    return (abs(total / (4.0 * ELEMENTARY_CHARGE * _VT * admittance.real) - 1.0),
            abs(admittance / point.contact_currents[0] - 1.0), [float(part / total) for part in parts])


def _check_noise(results_by_name):
    """See the case description."""
    from .carrier_models import CarrierModels
    from .noise import FLICKER_N, FLICKER_P, TerminalNoise
    from .small_signal import SmallSignalAnalysis
    errors, tolerances, shares = {}, {}, {}
    # below 1e10 Hz Re Y of the heterojunctions falls under the round-off of their 1e8 S/m face conductances
    systems = {**_heterojunctions(), **{source: _junction(source) for source in _PAIR_SOURCES}}
    for name, system in systems.items():
        for frequency in (1e6,) if name in _PAIR_SOURCES else (1e10, 1e12):
            key = f'{name}_{frequency:.0e}'
            errors[f'nyquist_{key}'], errors[f'admittance_{key}'], shares[key] = _equilibrium(system, frequency)
            tolerances[f'nyquist_{key}'] = 1e-9 if name in _PAIR_SOURCES else 1e-5
            tolerances[f'admittance_{key}'] = 1e-9
        if name in _PAIR_SOURCES:   # the source carries a large part of the noise: the check sees it
            errors[f'share_{name}'], tolerances[f'share_{name}'] = 0.0 if shares[key][1] > 0.3 else 1.0, 0.5
    # Hooge noise of a uniform bar: S_I / I^2 = alpha_H / (f N), the two contact cells with half of their cell each
    # (1 mV: at V_T the field also moves the extra charge of a fluctuation, 5e-4)
    cells, dx, donors, frequency = 21, 1e-8, 1e23, 10.0
    system, materials = _system(np.full(cells, dx), np.ones(cells, dtype=bool))
    system.add_doping(np.full(cells, donors), np.zeros(cells))
    for name, cell, voltage in (('left', 0, 0.0), ('right', cells - 1, 1e-3)):
        system.add_contact(name, np.arange(cells) == cell, voltage)
    system.set_inputs(materials, np.zeros(cells), _VT)
    system.solve()
    analysis = SmallSignalAnalysis(system, [0.0, 0.0], [], noise_terminals=(1,))
    try:
        noise = analysis.solve(frequency).noise
    finally:
        analysis.release()
    carriers = donors * float(system.cell_area[0])
    expected = sum(system.contact_currents(1)) ** 2 * (cells - 1.5) / (cells - 1) ** 2 / (carriers * frequency)
    errors['hooge'] = abs(float(noise.spectra[FLICKER_N, 0]) / expected - 1.0)
    errors['hooge_holes'] = float(noise.spectra[FLICKER_P, 0]) / expected
    tolerances.update(hooge=1e-6, hooge_holes=1e-6)
    try:   # refused before anything is computed
        TerminalNoise(_triangle_test_system(CarrierModels(), hall=((1.0, 0.9), (0.0, 0.0, 0.5))), None, None, ())
        errors['refuses_hall'] = 1.0
    except ValueError as error:
        errors['refuses_hall'] = 0.0 if 'hall_effect' in str(error) else 1.0
    tolerances['refuses_hall'] = 0.5
    outcome = _scaled(errors, tolerances)
    outcome['details']['shares'] = shares   # motion, pairs, traps
    return outcome


NOISE_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_noise_equilibrium',
        label='Drift-diffusion: thermal noise and mobility 1/f noise',
        description=('Equilibrium: the summed noise sources against 4 k T Re Y, and the admittance of the transposed '
                     'solve against the driven one (1e-9). Small heterojunctions with surface recombination and '
                     'interface traps at 1e10 and 1e12 Hz (cells, thermionic and Schottky faces, triangles, '
                     'tetrahedra; Boltzmann, and Fermi-Dirac with incomplete ionisation; 1e-5), and a pn junction '
                     'whose current passes through one pair process at a time: SRH, trap-assisted tunnelling, '
                     'radiative, Auger, band-to-band tunnelling, surface recombination (1e-9). Hooge noise of a biased '
                     'uniform bar against alpha_H I^2 / (f N) (1e-6). Noise beside hall_effect is '
                     'refused. The largest error over its own tolerance, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_noise),
)
