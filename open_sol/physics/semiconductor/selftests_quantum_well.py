"""Self-tests of the quantum_well feature (quantum_well_layer) on cpu, seconds: its tables against the scripting API of
open_sol.quantum_well, the homogenised layer and its refusals on a host 1D system, and an amplifier as a model file
against the same device with hand-made tables and material. Bands and gain themselves: quantum_well.selftests.
Registered by definition._selftest_cases."""
from dataclasses import replace

import numpy as np

from ...core.constants import C0, ELEMENTARY_CHARGE, PLANCK
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults
from ...model.spec import DerivedValueSpec, FeatureSpec, MaterialSpec, ModelSpec
from .selftests import _PHYSICS, _rectangle, _strip_model
from .selftests_light_emission import _light
from .selftests_small_signal import _VT, _system
from .selftests_transient import _contacts

_THICKNESS, _WAVELENGTH = 7e-9, 1.5e-6                      # In(0.53)Ga(0.47)As in InP: transition at about 0.8 eV
_PHOTON = PLANCK * C0 / (_WAVELENGTH * ELEMENTARY_CHARGE)   # eV


def _recipe(**params):
    """WellRecipe at 300 K of the feature with the given parameters (default: the InGaAs / InP well)."""
    from ...model.schema import resolve_values
    from .definition_quantum_well import QUANTUM_WELL_FEATURE
    from .quantum_well_layer import well_recipe
    return well_recipe(resolve_values(QUANTUM_WELL_FEATURE.params, {'thickness': _THICKNESS, **params}, {}), 300.0)


def _scripted_model(doping=0.0, thickness=_THICKNESS):
    """quantum_well.GainModel of the same well by the scripting API."""
    from ... import quantum_well as qw
    from ...core.model_check import reported_elsewhere
    stack = qw.quantum_wells(qw.ingaasp(0.4672, 1.0), thickness, qw.indium_phosphide(), outer_thickness=12e-9)
    return qw.GainModel(qw.solve_bands(stack, n_k=81), refractive_index=3.5, intraband_time=1e-13, doping=doping,
                        model_check=reported_elsewhere())


# ---- tables ----
def _check_tables(results_by_name):
    """Tables, material and transition of the feature against direct calls of the scripting API (the same arithmetic:
    1e-9), the row at transparency, donors in the wells, the direction of the transition with the thickness and the
    data of AlGaAs."""
    from ... import quantum_well as qw
    from .quantum_well_layer import absorption_issue, lowest_transition, subbands, well_tables
    checks = SubChecks()
    recipe = _recipe()
    tables, model = well_tables(recipe, 0.0, _WAVELENGTH), _scripted_model()
    material = qw.well_material(model, wavelength=_WAVELENGTH)
    for name in ('band_gap', 'dos_conduction', 'dos_valence', 'conduction_step', 'density'):
        checks.add_relative(name, getattr(tables.material, name), getattr(material, name), 1e-9)
    rows, rates = qw.gain_table(model.gain_map(np.array([_WAVELENGTH]), tables.injected), _WAVELENGTH)
    gains = np.array([gain for _, gain in rows])
    checks.add_error('gain', np.max(np.abs(tables.gain - gains)) / np.max(np.abs(gains)), 1e-9)
    checks.add_error('rate', np.max(np.abs(tables.rate / np.array([rate for _, rate in rates]) - 1.0)), 1e-9)
    row = int(np.argmin(np.abs(tables.injected - tables.transparency)))
    checks.add_relative('row_at_transparency', tables.injected[row], material.density, 1e-9)
    checks.add_error('no_gain_there', abs(tables.gain[row]) / np.max(np.abs(gains)), 1e-6)
    checks.add_relative('transition', lowest_transition(recipe), material.band_gap, 1e-6)
    checks.add('same_object_for_a_sweep', well_tables(_recipe(), 0.0, _WAVELENGTH) is tables)

    energies = [lowest_transition(_recipe(thickness=thickness)) for thickness in (5e-9, 7e-9, 9e-9)]
    checks.add('thinner_is_bluer', energies[0] > energies[1] > energies[2] > recipe.well.band_gap, value=energies)
    levels = subbands(recipe)
    checks.add_relative('levels_and_gap', recipe.well.band_gap + levels['electron'][0] + levels['hole'][0],
                        energies[1], 3e-3)   # lattice-matched to 1e-4: strain moves the edges by about 1e-3 eV
    checks.add('longer_wavelength_refused', absorption_issue(recipe, 1.8e-6) is not None
               and absorption_issue(recipe, _WAVELENGTH) is None)

    donors = 5e23
    doped = well_tables(recipe, -donors, _WAVELENGTH)
    checks.add_relative('donors_separation', doped.material.fermi_separation, _PHOTON, 1e-9)
    checks.add_relative('donors_density', doped.material.density, donors + doped.transparency, 1e-9)
    checks.add('donors_need_less_injection', 0.0 < doped.transparency < tables.transparency,
               value=[doped.transparency, tables.transparency])
    checks.add_relative('donors_mean', doped.density[-1], np.sqrt(recipe.density_max * (recipe.density_max + donors)),
                        1e-9)

    # AlGaAs: x = 0 is GaAs; gap at x = 0.3 by hand from the published Varshni data and bowing, 300 K
    gallium_arsenide = qw.ingaasp(1.0, 1.0, offsets='vurgaftman')
    checks.add_error('algaas_without_aluminium', max(
        abs(a - b) / abs(a) for a, b in zip(gallium_arsenide.edges(qw.GAAS_LATTICE_CONSTANT),
                                            qw.algaas(0.0).edges(qw.GAAS_LATTICE_CONSTANT))), 1e-9)
    checks.add_error('algaas_gap', abs(qw.algaas(0.3).band_gap - 1.8408), 1e-3)
    checks.add_raises('indirect_algaas', lambda: qw.algaas(0.6))
    gaas = lowest_transition(_recipe(material_system='algaas_gaas', thickness=8e-9))
    checks.add('gaas_well', 1.4225 < gaas < 1.55, value=gaas)
    checks.add_raises('custom_needs_data', lambda: _recipe(material_system='custom'))
    return checks.result(transition_energies=energies, transparency_density=tables.transparency)


# ---- the layer on a host system ----
_CELLS, _FIRST, _LAST = 10, 3, 7                            # wells in cells 3 to 6


def _layer_system(wells=1, light=None, mask=None, cell=3.5e-9, change=None, **options):
    """A 1D row InP | four cells of wells | InP with Fermi-Dirac statistics and band edges, its inputs set."""
    from .carrier_models import BAND_EDGES, FERMI_DIRAC, CarrierModels
    from .quantum_well_layer import QuantumWellLayer
    inside = (np.arange(_CELLS) >= _FIRST) & (np.arange(_CELLS) < _LAST)
    system, materials = _system(np.full(_CELLS, cell), np.ones(_CELLS, dtype=bool))
    system.set_carrier_models(CarrierModels(FERMI_DIRAC, False, BAND_EDGES))
    materials.update(electron_affinity=np.full(_CELLS, 4.38), band_gap=np.full(_CELLS, 1.344),
                     dos_conduction=np.full(_CELLS, 5.7e23), dos_valence=np.full(_CELLS, 1.1e25))
    if change is not None:
        change(materials)
    system.add_doping(np.zeros(_CELLS), np.zeros(_CELLS))
    _contacts(system, _CELLS)
    system.light = light
    system.well = QuantumWellLayer('wells self-test', inside if mask is None else mask, 0, wells, _recipe(), **options)
    system.set_inputs(materials, np.zeros(_CELLS), _VT)
    return system, inside


def _check_layer(results_by_name):
    """One 7 nm well drawn 14 nm thick: half the densities of states, gain f g(N) at the density f N, transparent at
    the photon energy (1e-4 eV), the edges counted from the InP beside it; two wells fill the layer; mirror images
    count; what the layer cannot hold is refused."""
    from .light_emission import AMPLIFIER
    from .quantum_well_layer import QuantumWellLayer, WellLaw, well_tables
    checks = SubChecks()

    def amplifier(mask):
        return _light(AMPLIFIER, _CELLS, mask, gain=WellLaw(), wavelength=_WAVELENGTH)

    inside = (np.arange(_CELLS) >= _FIRST) & (np.arange(_CELLS) < _LAST)
    tables = well_tables(_recipe(), 0.0, _WAVELENGTH)
    probes = tables.density[[10, 45, 55]]
    for wells, share in ((1, 0.5), (2, 1.0)):
        system, _ = _layer_system(wells, amplifier(inside))
        report = system.well.report()
        checks.add_relative(f'share_{wells}', report['layer_share'], share, 1e-12)
        checks.add_relative(f'states_{wells}', report['dos_conduction'], share * tables.material.dos_conduction, 1e-12)
        gains = system.light.gain.evaluate(share * probes)[0]
        expected = share * tables.gain[[10, 45, 55]]
        checks.add_error(f'gain_{wells}', np.max(np.abs(gains - expected)) / np.max(np.abs(expected)), 1e-9)
        coefficients = system.light.emission.evaluate(share * probes)[0] * (share * probes) ** 2
        checks.add_error(f'emission_{wells}', np.max(np.abs(
            coefficients / (share * tables.rate[[10, 45, 55]]) - 1.0)), 1e-9)
        checks.add_error(f'transparent_{wells}', abs(system.light.transparency_separation - _PHOTON), 1e-4)
    checks.add_relative('affinity', report['electron_affinity'], 4.38 + tables.material.conduction_step, 1e-12)
    half = np.arange(_CELLS) < 2                            # 7 nm of cells at the low end
    layer = QuantumWellLayer('mirrored', half, 0, 2, _recipe())
    layer.mirrors = (True, False)
    checks.add_relative('mirror_image', layer._layer_share(system), 1.0, 1e-12)

    def split(cells):
        return np.isin(np.arange(_CELLS), cells)

    def one_sided(materials):
        materials['electron_affinity'][_LAST:] = 4.5

    def other_barrier(materials):
        materials['band_gap'][:] = 1.127

    for name, text, call in (
            ('too_many_wells', 'do not fit', lambda: _layer_system(3)),
            ('layers_not_counted', 'separate layers', lambda: _layer_system(1, mask=split([2, 3, 6, 7]))),
            ('two_barriers', 'electron affinities', lambda: _layer_system(2, change=one_sided)),
            ('undescribed_barrier', 'band gap of', lambda: _layer_system(2, change=other_barrier)),
            ('light_beside_wells', 'inside the selection', lambda: _layer_system(2, amplifier(split([3, 4, 5, 6, 7])))),
            ('no_barrier', 'lies beside', lambda: _layer_system(5, mask=np.ones(_CELLS, dtype=bool)))):
        try:
            call()
            checks.add(name, False, value='nothing raised')
        except ValueError as error:
            checks.add(name, text in str(error), value=str(error))
    return checks.result()


# ---- a model file ----
_CELL, _SIDE = 1e-9, 40e-9
_LIGHT = {'mode': 'amplifier', 'wavelength': _WAVELENGTH, 'power': 1e-6, 'internal_loss': 500.0,
          'mode_x': _SIDE + 0.5 * _THICKNESS, 'mode_y': _CELL, 'mode_width_x': 3e-7}
_VOLTAGE = 0.95                                             # above the photon energy of 0.827 eV: gain


def _model_spec(wells=(), light=(), **settings):
    """An InGaAs well between p- and n-InP (1 nm cells, two high) that amplifies weak light, as a model file."""
    length, height = 2.0 * _SIDE + _THICKNESS, 2.0 * _CELL
    last = _SIDE + _THICKNESS
    spec = _strip_model(
        'Self-test: quantum well', (length, height), _CELL,
        [_rectangle('p_side', 0.0, _SIDE, height), _rectangle('well', _SIDE, last, height),
         _rectangle('n_side', last, length, height), _rectangle('anode_pad', 0.0, 2.0 * _CELL, height),
         _rectangle('cathode_pad', length - 2.0 * _CELL, length, height)],
        [FeatureSpec('p_doping', 'doping', ['p_side'], {'acceptors': 1e24}),
         FeatureSpec('n_doping', 'doping', ['n_side'], {'donors': 1e24}),
         FeatureSpec('anode', 'ohmic_contact', ['anode_pad'], {'voltage': _VOLTAGE}),
         FeatureSpec('cathode', 'ohmic_contact', ['cathode_pad'], {'voltage': 0.0}),
         FeatureSpec('wells', 'quantum_well', ['well'],
                     {'thickness': _THICKNESS, 'growth_axis': 'x', **dict(wells)}),
         FeatureSpec('light', 'light_emission', ['well'], {**_LIGHT, 'gain_model': 'quantum_well', **dict(light)}),
         FeatureSpec('spectrum', 'gain_spectrum', []), FeatureSpec('levels', 'well_subbands', [])],
        extra_settings={'statistics': 'fermi_dirac', 'band_model': 'band_edges', **settings})
    spec.materials = [MaterialSpec('inp', library='indium_phosphide', selection=['p_side', 'n_side']),
                      MaterialSpec('ingaas', library='in53_ga47_as', selection=['well'])]
    spec.derived_values = [DerivedValueSpec('transition', f'{_PHYSICS}_transition_energy_wells', [], 'expression')]
    return replace(spec, solver_defaults=cpu_defaults())


def _scripted_spec():
    """The same device without the feature: material and tables of the well made by hand with the scripting API."""
    from ... import quantum_well as qw
    from .quantum_well_layer import well_tables
    model = _scripted_model()
    material = qw.well_material(model, wavelength=_WAVELENGTH)
    injected = well_tables(_recipe(), 0.0, _WAVELENGTH).injected
    gains, rates = qw.gain_table(model.gain_map(np.array([_WAVELENGTH]), injected), _WAVELENGTH)
    spec = _model_spec(light={'gain_model': 'table', 'gain_table': [list(map(float, row)) for row in gains],
                              'spontaneous_table': [list(map(float, row)) for row in rates]})
    drift_diffusion = spec.physics[0]
    drift_diffusion.features = [feature for feature in drift_diffusion.features
                                if feature.type not in ('quantum_well', 'gain_spectrum', 'well_subbands')]
    spec.materials[1].properties = {
        'electron_affinity': 4.38 + material.conduction_step,   # 4.38 eV: library indium_phosphide
        **{name: float(getattr(material, name)) for name in ('band_gap', 'dos_conduction', 'dos_valence',
                                                             'n_intrinsic')}}
    spec.derived_values = []
    return spec


def _model_specs():
    return {'feature': _model_spec(), 'scripted': _scripted_spec()}


def _check_model(results_by_name):
    """The amplifier of the model file against its scripted twin (1e-4: the float32 material grid), results and scalars
    of the wells, the spectrum (zero gain at transparency), a file round trip and the validation messages."""
    from ...model.validate import validate
    checks = SubChecks()
    run, twin = results_by_name['feature'], results_by_name['scripted']
    light, reference = run.result(_PHYSICS, 'light'), twin.result(_PHYSICS, 'light')
    checks.add('amplifies', light['modal_gain'] > 0.0, value=light['modal_gain'])
    for name in ('modal_gain', 'added_power', 'spontaneous_rate', 'density_mean', 'quasi_fermi_separation'):
        checks.add_relative(name, light[name], reference[name], 1e-4)
    checks.add_relative('current', run.result(_PHYSICS, 'anode')['current'], twin.result(_PHYSICS, 'anode')['current'],
                        1e-4)
    wells = run.result(_PHYSICS, 'wells')
    checks.add_relative('layer_share', wells['layer_share'], 1.0, 1e-6)
    checks.add_relative('well_density', wells['well_density'], light['density_mean'], 1e-6)
    checks.add_relative('well_gain', light['modal_gain'] / light['confinement'], wells['well_gain'],
                        0.2)   # the mean gain against the gain of the mean density in a tilted well
    checks.add_relative('derived_value', float(run.summary()['derived']['transition']), wells['transition_energy'],
                        1e-9)
    levels = run.result(_PHYSICS, 'levels')
    checks.add('levels', len(levels['rows']) == max(wells['electron_subbands'], wells['hole_subbands']),
               value=levels['rows'])
    spectrum = run.result(_PHYSICS, 'spectrum')
    at_transparency = np.asarray(list(spectrum['series'].values())[1], dtype=np.float64)   # TE, 1 x transparency
    middle = np.interp(_WAVELENGTH, np.asarray(spectrum['x'], dtype=np.float64), at_transparency)
    checks.add_error('spectrum_transparent', abs(middle) / np.max(np.abs(at_transparency)), 0.02)

    spec = _model_spec()
    checks.add('round_trip', ModelSpec.from_dict(spec.to_dict()).to_dict() == spec.to_dict())

    def errors(model):
        return [issue.message for issue in validate(model) if issue.level == 'error']

    messages = errors(spec)
    checks.add('valid', not messages, value=messages)
    for name, text, model in (
            ('statistics_refused', 'fermi_dirac', _model_spec(statistics='boltzmann')),
            ('density_gradient_refused', 'quantum_correction', _model_spec(quantum_correction='density_gradient')),
            ('axis_refused', '3D model', _model_spec({'growth_axis': 'z'})),
            ('wavelength_refused', 'below the lowest transition', _model_spec(light={'wavelength': 1.8e-6})),
            ('thickness_refused', 'do not fit', _model_spec({'wells': 2})),
            ('custom_refused', 'layer_data', _model_spec({'material_system': 'custom'})),
            ('no_bound_level_refused', 'binds no', _model_spec({'well_gallium': 0.0, 'well_arsenic': 0.0}))):
        messages = errors(model)
        checks.add(name, any(text in message for message in messages), value=messages)
    alone = _model_spec()
    alone.physics[0].features = [feature for feature in alone.physics[0].features if feature.type != 'quantum_well']
    messages = errors(alone)
    checks.add('light_without_wells_refused', sum('there is none' in message for message in messages) == 3,
               value=messages)   # the light and the two monitors
    twice = _model_spec()
    twice.physics[0].features.append(FeatureSpec('more', 'quantum_well', ['n_side'], {'growth_axis': 'x'}))
    messages = errors(twice)
    checks.add('second_feature_refused', any('one quantum_well per physics' in text for text in messages),
               value=messages)
    return checks.result(modal_gain=light['modal_gain'], transition_energy=wells['transition_energy'])


_COUNTED = ' error = number of failed sub-checks, tolerance 0. Tolerances reasoned, not calibrated.'

QUANTUM_WELL_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_quantum_well_tables',
        label='Drift-diffusion quantum wells: tables',
        description=('Gain, emission and band data of the quantum_well feature for a 7 nm InGaAs / InP well against '
                     'direct calls of open_sol.quantum_well (1e-9), zero gain at the transparency density, wells with '
                     'donors, transition energy against the thickness, AlGaAs data. No device.' + _COUNTED),
        specs=lambda: {}, check=_check_tables, max_wall_time=60.0),
    SelfTestCase(
        name='semiconductor_quantum_well_layer',
        label='Drift-diffusion quantum wells: drawn layer',
        description=('A 1D row whose four middle cells (14 nm) stand for one or two 7 nm wells: densities of states, '
                     'gain and emission scale with the filled share (1e-9), transparency lies at the photon energy '
                     '(1e-4 eV), a mirror image counts; refusals of wells that do not fit, uncounted layers, '
                     'different or undescribed barriers and light outside the wells.' + _COUNTED),
        specs=lambda: {}, check=_check_layer, max_wall_time=60.0),
    SelfTestCase(
        name='semiconductor_quantum_well_model',
        label='Drift-diffusion quantum wells as a model',
        description=('An InGaAs / InP well amplifier (87 x 2 cells, cpu backend) as a model file against the same '
                     'device with gain table, emission table and material from the scripting API: gain, power, rates '
                     'and current (1e-4, the float32 material grid); spectrum, levels and scalars; file round trip; '
                     'validation errors.' + _COUNTED),
        specs=_model_specs, check=_check_model, max_wall_time=90.0),
)
