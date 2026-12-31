"""Model-layer definition of the electric side of a vibrating piezoelectric solid: electromechanical_coupling (coupling
of the vibration modes to a microwave resonator or line on one electrode) and microwave_optical_transducer (conversion
between microwaves and light through a vibration; solved by the quantum_noise study). Registered by definition.py (2D;
the transducer on rectangular cells only) and definition3d.py (tetrahedra). No cupy at module level."""
from ...core.constants import TETRAHEDRON_MESH
from ...core.mirror import mirror_faces
from ...model.definition_quantum import (ELECTROMECHANICAL_PARAM, MECHANICAL_BATH_FEATURE, TRANSDUCER_CIRCUIT_RESONATOR,
                                         TRANSDUCER_FEATURE, TRANSDUCER_PARAMS, TRANSDUCER_SERIES,
                                         QuantumFeatureRecord, attach, record_result)
from ...model.schema import QUANTUM_NOISE_STUDY, FeatureType, Issue, Param, feature_path
from .definition_common import MODAL_STUDIES, solid_study
from .definition_optomechanics import backward_scattering
from .definition_quantum_mech import _owning_physics
from .electromechanical import COUPLING_COLUMNS, ElectromechanicalCoupling

ELECTROMECHANICAL_FEATURE = 'electromechanical_coupling'
_OPTOMECHANICAL_FEATURE = 'optomechanical_coupling'   # = definition_optomechanics._FEATURE
_ELECTRODE_FEATURES = ('electrode', 'electrode_domain')
_LENGTH_AGREEMENT = 1e-9   # relative

_LENGTH_PARAM = Param(
    'length', 'float', 6.283185307e-5, label='Out-of-plane length', unit='m', min=0.0, min_exclusive=True,
    help='Length L along z turning charge, mass and capacitance per metre of depth into those of the device (the '
         'length of the optomechanical_coupling of the same solid). The coupling rate at a given total_capacitance '
         'grows as sqrt(L); k_eff_squared does not depend on it. Unused in geometry axisymmetric (whole rings).',
    tip='Size of the device perpendicular to the drawing. Use the same value as in the optomechanical coupling.')
_CIRCUIT_PARAMS = (
    Param('microwave_frequency', 'float', None, label='Microwave frequency', unit='Hz', min=0.0, min_exclusive=True,
          optional=True,
          help='Resonance frequency 1 / (2 pi sqrt(L C)) [Hz] of the microwave resonator with the vibrations left out; '
               'empty = in tune with each mode (at its loaded_frequency). coupling_rate grows as its square root.',
          tip='Frequency of the microwave resonator. Leave empty to tune it to each vibration.'),
    Param('total_capacitance', 'float', None, label='Total capacitance', unit='F', min=0.0, min_exclusive=True,
          optional=True,
          help='Capacitance [F] of the microwave resonator at the electrode: the electrode itself '
               '(clamped_capacitance) plus everything in parallel (coil, wiring). Must be at least '
               'clamped_capacitance (run error). Give this or impedance; with neither, the coupling_rate column is '
               'NaN.',
          tip='All the capacitance of the microwave resonator, including the electrode. Extra wiring capacitance '
              'weakens the coupling.'),
    Param('impedance', 'float', None, label='Resonator impedance', unit='Ohm', min=0.0, min_exclusive=True,
          optional=True,
          help='sqrt(L / C) [Ohm] of the microwave resonator, instead of total_capacitance: C = 1 / (2 pi f '
               'impedance).',
          tip='Characteristic impedance of the microwave resonator, instead of its capacitance. High impedance couples '
              'more strongly.'),
    Param('line_impedance', 'float', 50.0, label='Line impedance', unit='Ohm', min=0.0, min_exclusive=True,
          help='Wave impedance [Ohm] of a line connected straight to the electrode (columns line_linewidth, '
               'line_shift; no resonator).',
          tip='Impedance of a cable connected directly to the electrode, usually 50 Ohm.'),
)
_ELECTRODE_PARAM = Param(
    'electrode', 'str', '', label='Electrode',
    help='Name of the electrode (or electrode_domain) feature of this solid that the circuit is connected to; its '
         'connection must be voltage (the modes are solved with it at 0 V), and another voltage electrode is the '
         'ground.',
    tip='Name of the electrode that the microwave circuit is connected to.')


def _mirror_issues(vctx, path) -> list:
    """Error for a model with mirror planes (a symmetry feature or an optical mirror face)."""
    faces = mirror_faces(vctx.spec)
    if not faces:
        return []
    return [Issue('error', path, f"{', '.join(faces)}: a piezoelectric vibration is not modelled across a mirror plane "
                                 '(the mirror image of its potential depends on the crystal): draw the full structure')]


def piezo_optomechanics_issues(vctx, physics_spec, path) -> list:
    """Issues of a piezoelectric solid in an optomechanics study: the info on what g0 leaves out, errors for mirror
    planes and backward scattering (guided modes)."""
    issues = [Issue('info', path, 'piezoelectric: g0 counts the motion and strain of a vibration mode, not the '
                                  'electro-optic (Pockels) index change by the electric field the mode carries; the '
                                  'modes are solved with the voltage electrodes at 0 V')]
    if backward_scattering(physics_spec):
        issues.append(Issue('error', path, 'piezoelectric has no guided (2.5D) modes: backward scattering is not '
                                           'available'))
    return issues + _mirror_issues(vctx, path)


# ---- electromechanical_coupling ----
def _apply_coupling(ctx, solver, feature_spec, values, selection):
    if not solver.piezoelectric:
        raise ValueError(f"{ELECTROMECHANICAL_FEATURE} '{feature_spec.name}' needs piezoelectric on")
    if mirror_faces(ctx.spec):
        raise ValueError(f"{ELECTROMECHANICAL_FEATURE} '{feature_spec.name}': a piezoelectric vibration is not "
                         'modelled across a mirror plane: draw the full structure')
    whole_rings = getattr(solver, '_axisymmetric', False)   # charges already in C: no length along the hoop
    coupling = ElectromechanicalCoupling(
        feature_spec.name, values['electrode'], None if whole_rings else values.get('length'),
        values['microwave_frequency'],
        values['total_capacitance'], values['impedance'], values['line_impedance'])
    solver.electromechanical_couplings.append(coupling)
    return coupling


def _coupling_result(session, solver, coupling, feature_spec, options):
    return coupling.evaluate(solver).table


def _solid_settings(vctx, physics_spec):
    """Resolved settings of the solid ({} when they do not resolve: reported at the physics)."""
    try:
        settings = vctx.registry.physics_type(physics_spec.type).settings
    except KeyError:
        return {}
    return vctx.values(settings, physics_spec.settings if isinstance(physics_spec.settings, dict) else {}) or {}


def _electrode_connections(vctx, physics_spec) -> dict:
    """{name: connection} of the enabled electrodes of the solid (None: its values do not resolve)."""
    solid_type = vctx.registry.physics_type(physics_spec.type)
    connections = {}
    for feature in physics_spec.features:
        if feature.enabled and feature.type in _ELECTRODE_FEATURES:
            values = vctx.values(solid_type.feature_type(feature.type).params,
                                 feature.params if isinstance(feature.params, dict) else {})
            connections[feature.name] = None if values is None else values['connection']
    return connections


def _validate_coupling(vctx, physics_spec, feature_spec, values):
    """Errors: mirror planes, piezoelectric off, an electrode that is no enabled voltage electrode, no second voltage
    electrode, a resistive_load electrode, both total_capacitance and impedance. Warnings: no eigen-solve of this
    solid, a length other than its optomechanical_coupling's. Info: no resonator given."""
    path = feature_path(physics_spec, feature_spec)
    issues = _mirror_issues(vctx, path)
    study = solid_study(vctx.spec, physics_spec.name)
    if study not in MODAL_STUDIES:
        issues.append(Issue('warning', path, f'{ELECTROMECHANICAL_FEATURE} needs the vibration modes of an '
                                             f"{' / '.join(MODAL_STUDIES)} study (this solid runs {study}): its result "
                                             'will be missing'))
    if not _solid_settings(vctx, physics_spec).get('piezoelectric', True):
        issues.append(Issue('error', path, f'{ELECTROMECHANICAL_FEATURE} needs the piezoelectric setting of the solid'))
        return issues
    connections = _electrode_connections(vctx, physics_spec)
    name = values['electrode']
    if name not in connections:
        issues.append(Issue('error', path, f"electrode '{name}' is no enabled electrode of '{physics_spec.name}' "
                                           f"(enabled: {', '.join(connections) or 'none'})"))
    elif connections[name] not in (None, 'voltage'):
        issues.append(Issue('error', path, f"electrode '{name}' has connection {connections[name]}: set voltage (the "
                                           'modes are solved with it at 0 V, the circuit is described here)'))
    elif not any(connection in (None, 'voltage') for other, connection in connections.items() if other != name):
        issues.append(Issue('error', path, f"'{name}' is the only voltage electrode: a second one (the ground) must "
                                           'take the opposite charge'))
    for other, connection in connections.items():
        if connection == 'resistive_load' and other != name:
            issues.append(Issue('error', path, f"electrode '{other}' has a resistive_load, which damps the modes: the "
                                               'coupling is defined for undamped ones'))
    if values['total_capacitance'] is not None and values['impedance'] is not None:
        issues.append(Issue('error', path, 'give total_capacitance or impedance, not both'))
    elif values['total_capacitance'] is None and values['impedance'] is None:
        issues.append(Issue('info', path, 'without total_capacitance or impedance there is no microwave resonator: the '
                                          'columns total_capacitance, loaded_frequency and coupling_rate are NaN'))
    if 'length' in values:
        for feature in physics_spec.features:
            if not feature.enabled or feature.type != _OPTOMECHANICAL_FEATURE:
                continue
            other = vctx.values(vctx.registry.physics_type(physics_spec.type).feature_type(feature.type).params,
                                feature.params if isinstance(feature.params, dict) else {})
            if other is not None and abs(other['length'] - values['length']) > _LENGTH_AGREEMENT * values['length']:
                issues.append(Issue('warning', path, f"length {values['length']:g} m differs from the "
                                                     f"{other['length']:g} m of {_OPTOMECHANICAL_FEATURE} "
                                                     f"'{feature.name}': both describe the same device"))
    return issues


_COUPLING_DESCRIPTION = (
    'Coupling of every vibration mode of the last eigen-solve to the circuit on one electrode of a piezoelectric '
    'solid. The modes are those with every voltage electrode at 0 V. Result \'table\', one row per mode: '
    f"{', '.join(COUPLING_COLUMNS)}. electrode_charge theta [C/m]: charge on the electrode per metre of peak "
    'displacement; effective_mass m [kg] at the same reference; motional_capacitance C_m = theta^2 / (m w^2); '
    'clamped_capacitance C_0 of the electrode with the solid held still; k_eff_squared = C_m / (C_0 + C_m) (one mode; '
    'from solved open and short frequencies, (f_open^2 - f_short^2) / f_open^2, it differs by the other modes: a few '
    'per cent at k^2 ~ 0.2). With a microwave resonator of total capacitance C: loaded_frequency = f sqrt(1 + C_m / C) '
    'and coupling_rate g / (2 pi) = (f / 2) sqrt(C_m / C) sqrt(f_microwave / f_loaded) [Hz], the sign of theta (half '
    'the splitting of the two modes in tune; the sign matters only between modes). With a line of impedance Z on the '
    'electrode instead: line_linewidth = C_m w^2 Z / (1 + s^2) / (2 pi), line_shift = line_linewidth s / 2, s = w C_0 '
    'Z (first order: linewidth << frequency). A rigid motion gives NaN and a note. Not modelled: mirror planes (draw '
    'the full structure), a Bloch phase, damped modes, several driven electrodes, magnetostriction.')


def electromechanical_coupling_feature(grids):
    """The electromechanical_coupling FeatureType on the mesh kinds grids (2D: with the out-of-plane length)."""
    planar = TETRAHEDRON_MESH not in grids
    return FeatureType(
        ELECTROMECHANICAL_FEATURE, 'Electromechanical coupling', 'monitor', None,
        params=(_ELECTRODE_PARAM, *((_LENGTH_PARAM,) if planar else ()), *_CIRCUIT_PARAMS), result_kind='table',
        summary='Computes how strongly each vibration of a piezoelectric structure couples to a microwave resonator or '
                'cable connected to one of its electrodes.',
        description=_COUPLING_DESCRIPTION, apply=_apply_coupling, result=_coupling_result, validate=_validate_coupling,
        grids=grids)


# ---- microwave_optical_transducer: a stage of the quantum_noise study ----
def _apply_transducer(ctx, solver, feature_spec, values, selection):
    physics_spec = _owning_physics(ctx.spec, feature_spec)
    return attach(solver, QuantumFeatureRecord(feature_spec.name, TRANSDUCER_FEATURE, physics_spec.name, dict(values)))


def _transducer_result(session, solver, record, feature_spec, options):
    return record_result(record, f'the transducer is solved by the {QUANTUM_NOISE_STUDY} study (with a cavity_drive)')


def _validate_transducer(vctx, physics_spec, feature_spec, values):
    """Warning outside quantum_noise; there, errors without an electromechanical_coupling (or with several and none
    named), an optomechanical_coupling or a mechanical_bath on this solid, and for a resonator without capacitance /
    impedance or external_linewidth (the drive relations are checked by the study)."""
    path = feature_path(physics_spec, feature_spec)
    if vctx.spec.study.type != QUANTUM_NOISE_STUDY:
        return [Issue('warning', path, f'{TRANSDUCER_FEATURE} is solved only by the {QUANTUM_NOISE_STUDY} study (this '
                                       f'model runs {vctx.spec.study.type}): its result will be missing')]
    issues = []
    for feature_type, why in ((_OPTOMECHANICAL_FEATURE, 'the coupling of the vibration to the light'),
                              (MECHANICAL_BATH_FEATURE, 'the quality factor and bath temperature of the vibration')):
        if not any(feature.enabled and feature.type == feature_type for feature in physics_spec.features):
            issues.append(Issue('error', path, f'{TRANSDUCER_FEATURE} needs an enabled {feature_type} on this solid '
                                               f'({why})'))
    couplings = {feature.name: feature for feature in physics_spec.features
                 if feature.enabled and feature.type == ELECTROMECHANICAL_FEATURE}
    name = values[ELECTROMECHANICAL_PARAM]
    if not couplings:
        issues.append(Issue('error', path, f'{TRANSDUCER_FEATURE} needs an enabled {ELECTROMECHANICAL_FEATURE} on this '
                                           'solid (the electrode and its circuit)'))
    elif name and name not in couplings:
        issues.append(Issue('error', path, f"'{name}' is no enabled {ELECTROMECHANICAL_FEATURE} of this solid "
                                           f"({', '.join(couplings)})"))
    elif not name and len(couplings) > 1:
        issues.append(Issue('error', path, f"{len(couplings)} {ELECTROMECHANICAL_FEATURE} features "
                                           f"({', '.join(couplings)}): name one"))
    elif values['circuit'] == TRANSDUCER_CIRCUIT_RESONATOR:
        coupling = couplings[name] if name else next(iter(couplings.values()))
        raw = coupling.params if isinstance(coupling.params, dict) else {}
        if raw.get('total_capacitance') is None and raw.get('impedance') is None:
            issues.append(Issue('error', path, f"circuit resonator needs total_capacitance or impedance of '"
                                               f"{coupling.name}'"))
    if values['circuit'] == TRANSDUCER_CIRCUIT_RESONATOR and not values['external_linewidth'] > 0.0:
        issues.append(Issue('error', path, 'circuit resonator needs external_linewidth > 0 (its connection to the '
                                           'signal line)'))
    return issues


_TRANSDUCER_DESCRIPTION = (
    'Conversion of a microwave signal to light and back through the vibrations of this solid, in the quantum_noise '
    'study: the microwave resonator (or a line on the electrode), every bathed vibration mode and the driven optical '
    'resonance as one linear system at the main detuning of the cavity_drive, light-enhanced coupling g0 sqrt(photon '
    'number). '
    "Result 'xy' vs microwave frequency [Hz] (the light at laser + that frequency): "
    f"{', '.join(name for name, _unit in TRANSDUCER_SERIES)}. "
    'conversion_efficiency: photons out per photon in, line to optical_port, equal both ways. added_noise_up '
    '(microwave to light) and _down [photons at the input]: heat of the vibration, of the resonator loss and, '
    'downwards, of the photons arriving on the line, plus the amplification noise of the wrong optical sideband (also '
    'listed alone); inf without conversion. Extras at the peak: peak_frequency, peak_efficiency, bandwidth (full '
    'width at half the peak) [Hz], added_noise_up / _down and their shares noise_by_input_up / _down; of '
    'mechanical_mode alone: electromechanical_coupling_rate, optomechanical_coupling_rate [Hz], '
    'cooperativity_microwave C_em = 4 g_em^2 / (kappa_e Gamma) (line: gamma_e / Gamma), cooperativity_optical C_om, '
    'efficiency_resolved = eta_e eta_o 4 C_em C_om / (1 + C_em + C_om)^2 and bandwidth_resolved = Gamma (1 + C_em + '
    'C_om), exact in tune with narrow linewidths and resolved sidebands. Best conversion: laser one vibration '
    'frequency below the resonance (cavity_drive detuning -1, detuning_unit mechanical), C_em = C_om >> 1. The baths '
    'are rotating-wave (linewidth << frequency); an unstable system fails the run. Heating by absorbed light is not '
    'calculated: give what was measured, in the photon_bath of the mechanical_bath (occupation and damping against the '
    'photon number) for the vibration, as microwave_temperature for the circuit. Not modelled: squeezed drive light '
    '(error), light that changes the optical linewidth, the electro-optic index change by the electric field, and the '
    'effect of the circuit on the '
    'cooling, readout and feedback results.')


def transducer_feature(grids):
    """The microwave_optical_transducer FeatureType on the mesh kinds grids."""
    return FeatureType(
        TRANSDUCER_FEATURE, 'Microwave-optical transducer', 'monitor', None, params=TRANSDUCER_PARAMS, result_kind='xy',
        summary='Computes how well a microwave signal is turned into light (and back) by a vibration of a '
                'piezoelectric structure: the efficiency, the bandwidth and the noise added. For the quantum noise '
                'study.',
        description=_TRANSDUCER_DESCRIPTION, apply=_apply_transducer, result=_transducer_result,
        validate=_validate_transducer, grids=grids)
