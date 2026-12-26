"""Model-layer pieces of quantum wells in drift_diffusion (quantum_well_layer): the quantum_well feature (layer data ->
band data of the cells, gain and emission of a light_emission there), the results gain_spectrum and well_subbands,
scalar outputs and validation; imported by definition.py."""
import math

import numpy as np

from ...core.constants import TENSOR_MESH
from ...core.mirror import mirror_faces
from ...model.definition_helpers import is_axisymmetric, plain_number
from ...model.expressions import is_identifier
from ...model.geometry import bounding_box, expand_entities, z_extent
from ...model.schema import FeatureType, Issue, Param, feature_path, refusal_issue
from .carrier_models import BAND_EDGES, BOLTZMANN, FERMI_DIRAC, INTRINSIC_DENSITY
from .quantum_well_layer import (ALGAAS_GAAS, CUSTOM, CUSTOM_COLUMNS, INGAASP_INP, MATERIAL_SYSTEMS, absorption_issue,
                                 lowest_transition, well_recipe)
from .solver import WELL_SCALARS

QUANTUM_WELL_FEATURE_TYPE = 'quantum_well'
_LIGHT_FEATURE_TYPE = 'light_emission'   # = definition_light_emission.LIGHT_FEATURE_TYPE (it imports this module)
_DEFAULT_TEMPERATURE = 300.0             # of the setting temperature
_DEFAULT_WAVELENGTH = 1.55e-6            # of light_emission
_LARGEST_SHARE = 1.25                    # as quantum_well_layer refuses at the build
_UNITS = {'transition_energy': 'eV', 'transition_wavelength': 'm', 'electron_subbands': '1', 'hole_subbands': '1',
          'wavelength': 'm', 'transparency_density': '1/m^3', 'well_density': '1/m^3', 'well_gain': '1/m',
          'layer_share': '1', 'net_acceptors': '1/m^3', 'band_gap': 'eV', 'electron_affinity': 'eV',
          'conduction_step': 'eV', 'valence_step': 'eV', 'dos_conduction': '1/m^3', 'dos_valence': '1/m^3'}
_INGAASP = (('material_system', (INGAASP_INP,)),)
_ALGAAS = (('material_system', (ALGAAS_GAAS,)),)
_CUSTOM = (('material_system', (CUSTOM,)),)


# ---- feature ----
def _apply(ctx, solver, feature_spec, values, selection):
    return solver.set_quantum_well(feature_spec.name, ctx.domain_mask(selection.entities), values['growth_axis'],
                                   values['wells'], well_recipe(values, solver.temperature), values['barrier_affinity'])


def _result(session, solver, name, feature_spec, options):
    report = solver.well_report()
    columns = [key for key in _UNITS if key in report]
    return {'kind': 'table', 'columns': ['feature'] + columns, 'units': [''] + [_UNITS[key] for key in columns],
            'rows': [[name] + [float(report[key]) for key in columns]], **{key: float(report[key]) for key in columns}}


def _settings(physics_spec) -> dict:
    return physics_spec.settings if isinstance(physics_spec.settings, dict) else {}


def _well_features(physics_spec) -> list:
    return [feature for feature in physics_spec.features
            if feature.enabled and feature.type == QUANTUM_WELL_FEATURE_TYPE]


def has_quantum_well(physics_spec) -> bool:
    """Whether a quantum_well feature is enabled."""
    return bool(_well_features(physics_spec))


def _drawn_limit(vctx, physics_spec, feature_spec, axis):
    """Upper bound [m] of the thickness of the selection along the growth axis, mirror images included: the union of
    the extents of its objects; None when it does not resolve."""
    try:
        entities = expand_entities(vctx.spec, feature_spec.selection)
        extents = []
        for name in entities:
            if name not in vctx.shapes:
                return None   # 'all' or an object that failed (reported by the geometry checks)
            if axis == 'z':
                extents.append(z_extent(name, vctx.shapes))
            else:
                box = bounding_box(name, vctx.shapes)
                extents.append((box[0], box[2]) if axis == 'x' else (box[1], box[3]))
    except (KeyError, ValueError, TypeError):
        return None
    total, reached = 0.0, -math.inf
    for low, high in sorted(extents):
        total += max(high - max(low, reached), 0.0)
        reached = max(reached, high)
    images = 2.0 ** sum(face[0] == axis for face in mirror_faces(vctx.spec, physics_spec.name))
    return images * total if extents and math.isfinite(total) else None


def _validate(vctx, physics_spec, feature_spec, values):
    """Settings the wells need, the growth axis, one feature per physics; the bands of the wells (none bound), the
    wavelength of a guided mode in them and wells thicker than the selection (the build raises the same)."""
    path, settings = feature_path(physics_spec, feature_spec), _settings(physics_spec)
    issues = []

    def error(text):
        issues.append(Issue('error', path, text))

    others = [feature.name for feature in _well_features(physics_spec) if feature is not feature_spec]
    if others:
        error(f"one {QUANTUM_WELL_FEATURE_TYPE} per physics (also {', '.join(others)}): select the domains of all "
              'equal wells in one feature and set wells to their number')
    statistics, band_model = settings.get('statistics', BOLTZMANN), settings.get('band_model', INTRINSIC_DENSITY)
    if statistics != FERMI_DIRAC or band_model != BAND_EDGES:
        error(f"needs the physics settings statistics '{FERMI_DIRAC}' and band_model '{BAND_EDGES}' (they are "
              f"'{statistics}' and '{band_model}'): the wells are degenerate and lie below their barriers")
    if settings.get('quantum_correction', 'none') != 'none':
        error('no quantum_correction beside it: the subbands already hold the confinement of the wells')
    axis, three_d = values['growth_axis'], vctx.spec.is_3d
    if axis == 'z' and not three_d:
        error("growth_axis 'z' needs a 3D model")
    if axis == 'x' and is_axisymmetric(settings) and not three_d:
        error("an axisymmetric model has flat layers along y (its rotation axis) only: growth_axis 'y'")
    temperature = plain_number(settings.get('temperature', _DEFAULT_TEMPERATURE), vctx.parameters)
    if temperature is None or not temperature > 0.0:
        return issues   # reported at the setting
    try:
        recipe = well_recipe(values, temperature)
        lowest_transition(recipe)
    except ValueError as problem:
        error(str(problem))
        return issues
    except ImportError:   # scipy missing: reported by the linear solver's validation
        return issues
    for feature in physics_spec.features:
        params = feature.params if isinstance(feature.params, dict) else {}
        if not feature.enabled or feature.type != _LIGHT_FEATURE_TYPE or params.get('gain_model') != 'quantum_well' \
                or params.get('mode', 'led') == 'led':
            continue
        wavelength = plain_number(params.get('wavelength', _DEFAULT_WAVELENGTH), vctx.parameters)
        text = absorption_issue(recipe, wavelength) if wavelength is not None and wavelength > 0.0 else None
        if text is not None:
            error(f"{_LIGHT_FEATURE_TYPE} '{feature.name}': {text}")
    drawn = _drawn_limit(vctx, physics_spec, feature_spec, axis)
    needed = values['wells'] * values['thickness']
    if drawn is not None and needed > _LARGEST_SHARE * drawn:
        issues.append(refusal_issue(
            vctx.spec, path, f"{values['wells']} well(s) of {values['thickness'] * 1e9:.4g} nm do not fit into the "
            f'selection, at most {drawn * 1e9:.4g} nm thick along {axis} (mirror images included)',
            'the carriers of the wells are squeezed into the drawn layer: sheet densities and gain stay right, drift '
            'distances and fields in it do not'))
    return issues


QUANTUM_WELL_FEATURE = FeatureType(
    QUANTUM_WELL_FEATURE_TYPE, 'Quantum wells', 'domain_condition', 'domain', result_kind='table',
    params=(
        Param('material_system', 'choice', INGAASP_INP, label='Material system', choices=MATERIAL_SYSTEMS,
              choice_labels=((INGAASP_INP, 'InGaAsP / InP'), (ALGAAS_GAAS, 'InGaAs / AlGaAs on GaAs'),
                             (CUSTOM, 'Own band data')),
              help="Band data of well and barrier (quantum_well.materials: Vurgaftman et al., J. Appl. Phys. 89, 5815 "
                   "(2001)). 'ingaasp_inp': In(1-x)Ga(x)As(y)P(1-y) well, InP or lattice-matched InGaAsP barrier, 39 % "
                   "of the gap difference in the conduction band; 'algaas_gaas': In(x)Ga(1-x)As well (x = 0: GaAs), "
                   "Al(x)Ga(1-x)As barrier, offsets of the paper; 'custom': the table layer_data. Strain on the "
                   'substrate is included; whether a strained layer grows without defects is not checked.',
              tip='Semiconductors of the wells and of the barriers around them.'),
        Param('well_gallium', 'float', 0.4672, label='Gallium share of the well', unit='1', min=0.0, max=1.0,
              visible_if=_INGAASP,
              help='x of In(1-x)Ga(x)As(y)P(1-y); 0.4672 with arsenic 1 is In(0.53)Ga(0.47)As, lattice-matched to InP; '
                   'less gallium: compressive strain.',
              tip='Share of gallium among indium and gallium in the well. Less than the default squeezes the well and '
                  'shifts its light to longer wavelengths.'),
        Param('well_arsenic', 'float', 1.0, label='Arsenic share of the well', unit='1', min=0.0, max=1.0,
              visible_if=_INGAASP, help='y of In(1-x)Ga(x)As(y)P(1-y); 1 = InGaAs.',
              tip='Share of arsenic among arsenic and phosphorus in the well; 1 means no phosphorus.'),
        Param('barrier_gap_wavelength', 'float', None, label='Band-gap wavelength of the barrier', unit='m', min=0.0,
              min_exclusive=True, optional=True, visible_if=_INGAASP,
              help='Vacuum wavelength of the 300 K gap of the lattice-matched InGaAsP barrier (1.1e-6 = library '
                   'ingaasp_gap_1100nm); empty: InP. It must be the material drawn beside the wells.',
              tip='Barrier composition named by the wavelength of its band gap, as growers do (Q1.1, Q1.3); empty '
                  'means indium phosphide.'),
        Param('well_indium', 'float', 0.0, label='Indium share of the well', unit='1', min=0.0, max=1.0,
              visible_if=_ALGAAS, help='x of In(x)Ga(1-x)As on GaAs (compressive); 0 = GaAs.',
              tip='Share of indium in the well; 0 is gallium arsenide.'),
        Param('barrier_aluminium', 'float', 0.3, label='Aluminium share of the barrier', unit='1', min=0.0, max=0.45,
              visible_if=_ALGAAS, help='x of Al(x)Ga(1-x)As, direct gap only (x <= 0.45); 0 = GaAs.',
              tip='Share of aluminium in the barriers; more makes the wells deeper.'),
        Param('layer_data', 'table', None, label='Band data of well and barrier', optional=True,
              columns=CUSTOM_COLUMNS, visible_if=_CUSTOM,
              help='Two rows, the well and the barrier, at the lattice temperature, unstrained: gap, valence edge (one '
                   'energy scale for both), electron mass (free electron masses), Luttinger parameters gamma1-3, Kane '
                   'energy E_P, lattice constant, deformation potentials a_c (< 0), a_v (> 0: shift of the valence '
                   'edge itself, the opposite of tables where gap potential = a_c + a_v) and b (< 0), elastic '
                   'constants.',
              tip='Band parameters of the two materials from the literature: the first row is the well, the second the '
                  'barrier.'),
        Param('substrate_lattice', 'float', None, label='Lattice constant of the substrate', unit='m', min=0.0,
              min_exclusive=True, optional=True, visible_if=_CUSTOM,
              help='Sets the strain of both layers of layer_data; the lattice constant of the layers: no strain.',
              tip='Atom spacing of the crystal the layers are grown on.'),
        Param('thickness', 'float', 7e-9, label='Thickness of a well', unit='m', min=0.0, min_exclusive=True,
              help='Of one well. The drawn selection may be thicker (wells and barriers as one layer): layer_share = '
                   'wells x thickness / drawn thickness scales densities of states, gain and emission.',
              tip='Thickness of one well. Thinner wells have a larger transition energy: shorter wavelength.'),
        Param('wells', 'int', 1, label='Number of wells', min=1,
              help='Equal wells in the whole selection along the growth axis, mirror images included: 5 for five well '
                   'domains selected together, or for one domain that stands for five wells and their barriers. The '
                   'wells do not couple (barriers of more than about 5 nm, a rough number).',
              tip='How many equal wells the selected domains hold in total, however they are drawn.'),
        Param('growth_axis', 'choice', 'y', label='Growth axis', choices=('x', 'y', 'z'),
              help='Axis normal to the layers; z in 3D models only. The selection must have one thickness along it.',
              tip='Direction in which the layers are stacked.'),
        Param('polarisation', 'choice', 'te', label='Polarisation of the light', choices=('te', 'tm'),
              choice_labels=(('te', 'TE (field in the layers)'), ('tm', 'TM (field across the layers)')),
              help='Electric field of the guided mode in the plane of the wells (te) or along the growth axis (tm).',
              tip='Compressed or unstrained wells amplify mostly TE light, stretched ones TM light.'),
        Param('refractive_index', 'float', 3.5, label='Refractive index of the well', unit='1', min=1.0,
              help='Real index of the well at the photon energy: gain ~ 1 / n, spontaneous rate ~ n.',
              tip='Sets the strength of gain and emission.'),
        Param('intraband_time', 'float', 1e-13, label='Intraband relaxation time', unit='s', min=0.0,
              min_exclusive=True,
              help='Dephasing time of the transitions; line width hbar / time (0.1 ps: 6.6 meV) must stay below about '
                   'k T. An assumption of every gain calculation of this kind: it sets the peak gain.',
              tip='How long an electron keeps its state between collisions; shorter blurs the gain spectrum and lowers '
                  'its peak.'),
        Param('gap_shift', 'float', 0.0, label='Band-gap shift', unit='eV', max=0.5, min=-0.5,
              help='Added to every transition energy (band gap of the crowded well, < 0), the same at every density; '
                   'counted in the valence band. Not modelled: measure or estimate it.',
              tip='Correction of the transition energy, e.g. to match a measured wavelength. Carriers in the well make '
                  'it a little smaller.'),
        Param('barrier_thickness', 'float', 12e-9, label='Barrier thickness for the subbands', unit='m', min=2e-9,
              help='Barrier on each side of the well in the subband calculation: thicker than the tail of the bound '
                   'states. Not the drawn barrier.',
              tip='Only for the calculation of the energy levels; the default suits wells with deep barriers.'),
        Param('barrier_affinity', 'float', None, label='Electron affinity of the barrier', unit='eV', optional=True,
              help='chi the well edges are counted from (chi_well = chi + depth of the lowest electron level). Empty: '
                   'the electron_affinity of the cells beside the selection along growth_axis, whose band gap must be '
                   'that of the barrier within 0.05 eV.',
              tip='Leave empty when the barrier material is drawn beside the wells.'),
        Param('density_max', 'float', 1e25, label='Largest density of the tables', unit='1/m^3', min=1e22,
              help='Injected carriers per volume of the wells up to which gain and emission are tabulated (four '
                   'decades, 61 rows). A converged density beyond it is refused; below the first row the gain follows '
                   'its tangent and the emission N^2.',
              tip='Raise it when a run reports a density beyond the table.')),
    summary='Makes the selected thin layers quantum wells: energy levels, transition wavelength, gain and light '
            'emission are calculated from the layer materials and the thickness. For LEDs, optical amplifiers and '
            'laser diodes.',
    description='Solves the subbands of one well between its barriers (effective-mass electrons, 4x4 k.p holes, '
                'strain) and its free-carrier gain and spontaneous emission at the temperature of the physics '
                '(open_sol.quantum_well, once per set of values: a sweep reuses it), and hands the device one '
                'consistent layer: (1) in the selected cells band_gap, electron_affinity, dos_conduction and '
                'dos_valence (so n_i) of the material are replaced; band edges at the lowest subbands, N_c and N_v '
                'such that both quasi-Fermi levels are those of the well at the transparency density of the light '
                '(without guided light: at the lowest transition), approximate elsewhere. Mobility, lifetime, eps_dc '
                "and Auger stay the material's. (2) A light_emission whose active region lies in the selection takes "
                'the spontaneous emission of the wells unless it has a spontaneous_table, and with gain_model '
                "'quantum_well' their gain at its wavelength. The selected cells are filled with the mean of wells "
                'and drawn thickness (layer_share f = wells x thickness / drawn thickness): densities of the solution '
                'are f x those in the wells, and confinement of light_emission counts the light in the selected cells '
                '(confinement of the wells / f); recombination of n^3 needs C / f^2 (a warning gives the factor). '
                "Doping of the selected cells is taken as doping of the wells. Needs statistics 'fermi_dirac', "
                "band_model 'band_edges', a semiconductor material on the selection and barrier cells beside it; no "
                'coupled lattice temperature (gain and subbands belong to one temperature; the setting temperature '
                'works, with temperature_laws for the other layers), no quantum_correction, tensor meshes. Not in it: '
                'excitons, Coulomb enhancement, coupling between wells, the field across the wells (quantum-confined '
                "Stark effect), capture time. Result 'table' and extras: transition_energy [eV] and _wavelength [m], "
                'number of bound subbands, wavelength of the tables, transparency_density (injected, per volume of '
                'the wells), well_density and well_gain of the solution (means in the wells), layer_share and the '
                'replaced band data. Scalars for sweeps: transition_energy_<name>, transition_wavelength_<name>, '
                'transparency_density_<name>. gain_spectrum and well_subbands plot the spectra and list the levels.',
    apply=_apply, result=_result, validate=_validate, grids=(TENSOR_MESH,))


# ---- results of the wells ----
GAIN, EMISSION = 'gain', 'spontaneous_emission'
WAVELENGTH, DENSITY = 'wavelength', 'density'
_SPECTRUM_SHARES = (0.5, 1.0, 1.5, 2.0, 3.0)   # of the transparency density: default densities of the spectra
_DENSITY_POINTS, _PEAK_WAVELENGTHS = 25, 121   # of quantity against the density


def _validate_monitor(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    if not has_quantum_well(physics_spec):
        return [Issue('error', path, f'{feature_spec.type} reads the {QUANTUM_WELL_FEATURE_TYPE} feature of the '
                                     'physics: there is none')]
    low, high = values.get('wavelength_min'), values.get('wavelength_max')
    if low is not None and high is not None and not low < high:
        return [Issue('error', path, 'wavelength_min must be below wavelength_max')]
    return []


def _apply_monitor(ctx, solver, feature_spec, values, selection):
    return values


def _spectrum_result(session, solver, values, feature_spec, options):
    well = solver._require_wells()
    tables, emits = well.tables, values['quantity'] == EMISSION
    limits = (values['wavelength_min'], values['wavelength_max'])
    unit = '1/(s m^3 eV)' if emits else '1/m'
    names = ['spontaneous_emission'] if emits else ['gain_te', 'gain_tm']
    if values['versus'] == WAVELENGTH:
        densities = values['densities'] or [share * tables.transparency for share in _SPECTRUM_SHARES]
        spectra = solver.well_spectra(densities, limits, int(values['points']))
        series = {f'{name.removeprefix("gain_")} N={density:.4g}' if not emits else f'N={density:.4g}':
                  getattr(spectra, name)[:, k] for name in names for k, density in enumerate(densities)}
        x, x_label, x_unit = spectra.wavelengths, 'Wavelength', 'm'
    else:
        injected = np.geomspace(1e-2 * well.recipe.density_max, well.recipe.density_max, _DENSITY_POINTS)
        x, x_label, x_unit = injected, 'Injected density in the wells', '1/m^3'
        if emits:
            unit = '1/(s m^3)'
            series = {'spontaneous_rate': np.interp(injected, tables.injected, tables.rate)}
        else:
            spectra = solver.well_spectra(injected, limits, _PEAK_WAVELENGTHS)
            series = {f'gain at {tables.wavelength * 1e9:.5g} nm': np.interp(injected, tables.injected, tables.gain),
                      'peak te': spectra.peak('te').gain, 'peak tm': spectra.peak('tm').gain}
    return {'kind': 'xy', 'x': x, 'x_label': x_label, 'x_unit': x_unit,
            'y_label': 'Spontaneous emission' if emits else 'Material gain', 'series': series,
            'series_units': dict.fromkeys(series, unit)}


GAIN_SPECTRUM_FEATURE = FeatureType(
    'gain_spectrum', 'Gain spectrum of the wells', 'monitor', None, result_kind='xy',
    params=(
        Param('quantity', 'choice', GAIN, label='Quantity', choices=(GAIN, EMISSION),
              choice_labels=((GAIN, 'Material gain (TE, TM)'), (EMISSION, 'Spontaneous emission')),
              help='Gain [1/m] per thickness of the wells, > 0 amplifies; or the spontaneous emission [1/(s m^3 eV)] '
                   'of a uniform medium, its integral [1/(s m^3)] against the density.',
              tip='What to plot: amplification of guided light, or the light emitted in all directions.'),
        Param('versus', 'choice', WAVELENGTH, label='Plotted against', choices=(WAVELENGTH, DENSITY),
              choice_labels=((WAVELENGTH, 'Wavelength'), (DENSITY, 'Carrier density')),
              help="'wavelength': one curve per density; 'density': the gain at the wavelength of the light_emission "
                   '(without guided light at the lowest transition) and the peak gains, over two decades up to '
                   'density_max.',
              tip='Horizontal axis of the plot.'),
        Param('densities', 'float_list', None, label='Carrier densities', unit='1/m^3', optional=True, min=0.0,
              min_exclusive=True, visible_if=(('versus', (WAVELENGTH,)),),
              help='Injected densities per volume of the wells, one curve each; empty: 0.5, 1, 1.5, 2 and 3 x the '
                   'transparency density.',
              tip='One curve per value; empty picks values around the density where the wells start to amplify.'),
        Param('wavelength_min', 'float', None, label='Shortest wavelength', unit='m', min=0.0, min_exclusive=True,
              optional=True, help='Empty: a little beyond the gain region of the largest density.',
              tip='Left end of the spectrum; empty chooses it.'),
        Param('wavelength_max', 'float', None, label='Longest wavelength', unit='m', min=0.0, min_exclusive=True,
              optional=True, help='Empty: a little below the lowest transition.',
              tip='Right end of the spectrum; empty chooses it.'),
        Param('points', 'int', 201, label='Points', min=3, visible_if=(('versus', (WAVELENGTH,)),),
              help='Wavelengths of the spectrum, equally spaced.', tip='Number of wavelengths in the plot.')),
    summary='Shows which wavelengths the quantum wells amplify, and how much, at several carrier densities.',
    description="Result 'xy' of the quantum_well feature of this physics, with its data and the doping of its cells; "
                'the bias of the device does not enter. Gain changes sign at the quasi-Fermi separation. Series versus '
                "wavelength: 'te N=<density>' and 'tm N=<density>' (spontaneous emission: 'N=<density>') per "
                "density, the number as %.4g in 1/m^3; versus density: 'gain at <design wavelength in nm> nm', "
                "'peak te' and 'peak tm' (spontaneous emission: 'spontaneous_rate').",
    apply=_apply_monitor, result=_spectrum_result, validate=_validate_monitor, grids=(TENSOR_MESH,))


def _subband_result(session, solver, values, feature_spec, options):
    levels = solver.well_subbands()
    electrons, holes, heavy = levels['electron'], levels['hole'], levels['heavy_share']
    rows = [[f'level {k + 1}', float(electrons[k]) if k < electrons.size else math.nan,
             float(holes[k]) if k < holes.size else math.nan, float(heavy[k]) if k < heavy.size else math.nan]
            for k in range(max(electrons.size, holes.size))]
    return {'kind': 'table', 'columns': ['level', 'electron_energy', 'hole_energy', 'heavy_hole_share'],
            'units': ['', 'eV', 'eV', '1'], 'rows': rows}


WELL_SUBBANDS_FEATURE = FeatureType(
    'well_subbands', 'Energy levels of the wells', 'monitor', None, params=(), result_kind='table',
    summary='Lists the energy levels of electrons and holes in the quantum wells.',
    description="Result 'table' of the quantum_well feature of this physics: the bound subbands at zero in-plane "
                'momentum, electron_energy and hole_energy [eV] above the (strained) band edges of the well, '
                'heavy_hole_share 1 for a heavy and 0 for a light hole; nan where a row has no such level.',
    apply=_apply_monitor, result=_subband_result, validate=_validate_monitor, grids=(TENSOR_MESH,))
QUANTUM_WELL_FEATURES = (QUANTUM_WELL_FEATURE, GAIN_SPECTRUM_FEATURE, WELL_SUBBANDS_FEATURE)


# ---- physics level ----
def well_scalar_names(physics_spec) -> list:
    """Scalar outputs of the quantum_well feature (DriftDiffusionPhysics.scalars)."""
    return [f'{prefix}{feature.name}' for feature in _well_features(physics_spec)[:1] if is_identifier(feature.name)
            for prefix in WELL_SCALARS]
