"""Stages of the quantum_noise study for light that film waves turn around (optomechanical_coupling with scattering
counter_propagating): the cavity drive with the wave that runs with the laser and the one against it, the spectra
of the light that leaves in both directions, and the relations between the features."""
# Physics: open_sol.quantum.counter_propagating (header). The waves come in pairs. Without a flow in the film both
# have one frequency; with vortices or a persistent current the solved wave (order +2 M, around the axis like light of
# order M, the way of the laser) is the one with the light, and its coupling gives the partner from the reversed flow
# (`opposite_waves`). Dispersive waves of the same resonance and the detectors of one driven resonance are refused,
# not mixed in.
import math

import numpy as np

from ..core.constants import HBAR
from ..core.model_check import model_check_of
from .definition_quantum import (BACKWARD_POWER_PARAM, CAVITY_DRIVE_FEATURE, FEEDBACK_COOLING_FEATURE, HEAT_FIELDS,
                                 HEATING_FIELD, HEAT_STATED, LIGHT_HEATING_FEATURE, MECHANICAL_BATH_FEATURE,
                                 MODE_SPLITTING_PARAM, OPTICAL_MODE_PARAM, PHOTON_BATH_PARAM,
                                 QUANTUM_READOUT_FEATURE, SAME_PHOTONS, SCATTERING_COLUMNS, SCATTERING_HEAT_COLUMNS,
                                 SCATTERING_HEAT_SERIES, SCATTERING_SERIES, SCATTERING_WAVE_SERIES,
                                 SIDEBAND_SERIES, SIDEBAND_SPECTRUM_FEATURE, STEADY_PHOTONS, TRANSDUCER_FEATURE,
                                 WAVE_SENSES, WAVE_SPLITTING_PARAM, add_power_split, bath_modes, heating_warning,
                                 hz_to_rad, mode_series_name, noticed_heating, rad_to_hz)
from .schema import Issue, feature_path
from .study import LogEvent

COUNTER_PROPAGATING = 'counter_propagating'       # = physics.superfluid.optomechanics (this layer stays below physics)
SCATTERING_DRIVE_ONLY = (BACKWARD_POWER_PARAM, MODE_SPLITTING_PARAM, WAVE_SPLITTING_PARAM)
_ONE_RESONANCE_FEATURES = (QUANTUM_READOUT_FEATURE, FEEDBACK_COOLING_FEATURE, TRANSDUCER_FEATURE)
_TURNED_SHARE = 0.05         # photons in the sidebands / of the laser above which the pump is no longer constant
_SEVERAL_STATES = 0.1        # = quantum.counter_propagating.SEVERAL_STATES
_LOW_SHARE = 0.6             # share of a wave's shape in its partner below which their pairing is a guess
_NO_ABSORPTION = 1e-9        # absorption / linewidth up to which it is the round-off of a lossless solve
_FILM_TYPES = 'superfluid_film'      # start of the type names of physics.superfluid
_LOW_QUALITY = 100.0         # Q of a wave below which a note says that the bath is a rotating-wave one


# ---- relations (validation and run) ----
def mixed_text(film, coupling, other) -> str:
    return (f"'{film}.{coupling}' turns the driven light around, '{other}' shifts its resonance: the two in one run "
            'are not modelled. Disable one of the couplings')


def scattering_drive_problems(values) -> list:
    """What a cavity_drive (resolved values) cannot be when its light is turned around."""
    problems = []
    if values['input_state'] != 'coherent':
        problems.append(f"input_state {values['input_state']}: with counter-propagating light only an ideal laser "
                        '(coherent) is modelled')
    if values['detuning_reference'] != 'effective':
        problems.append("detuning_reference bare: the stored light also shifts the resonance through the even change "
                        'of the film, which waves with crests around the axis do not contain. Use effective: the '
                        'detuning from the resonance as it is under this light')
    if values.get(BACKWARD_POWER_PARAM) and values.get(MODE_SPLITTING_PARAM):
        problems.append(f'{BACKWARD_POWER_PARAM} and {MODE_SPLITTING_PARAM} together: the result depends on the phase '
                        'between the two light waves and the roughness, which is not known. Set one of them to 0')
    if values.get(WAVE_SPLITTING_PARAM):
        problems += [f'{WAVE_SPLITTING_PARAM} and {name} together: the result depends on the phase between the uneven rim '
                     'and the light that comes from behind, which is not known. Set one of them to 0'
                     for name in (BACKWARD_POWER_PARAM, MODE_SPLITTING_PARAM) if values.get(name)]
    return problems


RESTING_HEAT = (f'{BACKWARD_POWER_PARAM} or {MODE_SPLITTING_PARAM} together with the heat of the absorbed light: light '
                'from both sides also heats in a pattern at rest, which is not modelled. Set both to 0, or switch the '
                'heating off')


def unscattered_drive_problems(values) -> list:
    """Settings of light and waves running both ways on a drive that no wave turns around."""
    return [f'{name} has an effect only where an optomechanical_coupling of scattering {COUNTER_PROPAGATING} names '
            'this resonance: set it to 0' for name in SCATTERING_DRIVE_ONLY if values.get(name)]


def scattering_relation_issues(enabled, scattering, dispersive, drive, drive_values) -> list:
    """Errors of a quantum_noise model; enabled, scattering, dispersive: [(physics, feature)] of the enabled features
    and of the couplings to the driven resonance of either kind; drive: (physics, feature)."""
    drive_path, issues = feature_path(*drive), []
    if not scattering:
        issues += [Issue('error', drive_path, text) for text in unscattered_drive_problems(drive_values)]
        issues += [Issue('error', feature_path(physics, feature),
                         f'{SIDEBAND_SPECTRUM_FEATURE} shows the light that waves turn around: it needs an '
                         f"optomechanical_coupling of scattering {COUNTER_PROPAGATING} to the resonance of the "
                         f"{CAVITY_DRIVE_FEATURE} '{drive[1].name}'")
                   for physics, feature in enabled if feature.type == SIDEBAND_SPECTRUM_FEATURE]
        return issues
    issues += [Issue('error', feature_path(physics, feature),
                     mixed_text(scattering[0][0].name, scattering[0][1].name, f'{physics.name}.{feature.name}'))
               for physics, feature in dispersive]
    if drive_values:
        issues += [Issue('error', drive_path, text) for text in scattering_drive_problems(drive_values)]
        if ((drive_values.get(BACKWARD_POWER_PARAM) or drive_values.get(MODE_SPLITTING_PARAM))
                and any(feature.type == LIGHT_HEATING_FEATURE and physics.name in {film.name for film, _ in scattering}
                        for physics, feature in enabled)):
            issues.append(Issue('error', drive_path, RESTING_HEAT))
    for physics, feature in enabled:
        if feature.type in _ONE_RESONANCE_FEATURES:
            issues.append(Issue('error', feature_path(physics, feature), _detector_text(feature.type, scattering[0])))
        elif feature.type == SIDEBAND_SPECTRUM_FEATURE and physics.name != drive[0].name:
            issues.append(Issue('error', feature_path(physics, feature), f"the {CAVITY_DRIVE_FEATURE} is on "
                                                                          f"'{drive[0].name}': put it on that physics"))
    return issues


def standing_text(film, coupling) -> str:
    return (f"'{film}.{coupling}': film_wave standing: the noise of the light needs the two waves that run around the "
            'axis one by one (without a flow they are the same motion as the two standing patterns). Set film_wave to '
            'travelling')


def _detector_text(kind, scattering) -> str:
    physics, feature = scattering
    return (f"{kind} works on one resonance whose frequency the motion shifts, but '{physics.name}.{feature.name}' "
            f'turns the light around: use {SIDEBAND_SPECTRUM_FEATURE} for the light that leaves, or disable one of the '
            'two')


# ---- run ----
def scattering_couplings(run, record) -> dict:
    """{film: evaluated coupling} of counter-propagating light with the resonance driven by `record`, {} without one;
    ValueError when a dispersive coupling names the same resonance."""
    found, dispersive = {}, []
    for name in run.mechanical:
        for coupling in getattr(run.solver(name), 'optomechanical_couplings', ()):
            if (coupling.optical_physics != record.physics or coupling.table is None
                    or int(coupling.optical_mode) != int(record.values[OPTICAL_MODE_PARAM])):
                continue
            if coupling.table.get('dispersive', True):
                dispersive.append(f'{name}.{coupling.name}')
            else:
                found.setdefault(name, coupling)
    if found and dispersive:
        name, coupling = next(iter(found.items()))
        raise ValueError(mixed_text(name, coupling.name, dispersive[0]))
    return found


def _running_waves(run, record, couplings) -> tuple:
    """([quantum_seam.RunningWaveData]: the bathed waves of every film, each with the light, then against it, notes)."""
    from .quantum_seam import RunningWaveData
    label = f"{CAVITY_DRIVE_FEATURE} '{record.feature}'"
    baths = [bath for bath in run.records_of(MECHANICAL_BATH_FEATURE) if bath.physics in couplings]
    missing = [name for name in couplings if name not in {bath.physics for bath in baths}]
    if missing:
        raise ValueError(f"{label}: {', '.join(missing)} scatter(s) the driven resonance of '{record.physics}' but "
                         f'have no {MECHANICAL_BATH_FEATURE} (quality factor and bath temperature of the waves): add '
                         'one')
    waves, notes = [], []
    partners = {name: coupling.opposite_waves(run.solver(record.physics), run.solver(name))
                for name, coupling in couplings.items()}
    for bathed in bath_modes(run.session, baths, {name: coupling.name for name, coupling in couplings.items()}):
        name, number = bathed['physics'], bathed['mode']
        if PHOTON_BATH_PARAM in bathed:
            raise ValueError(f"{label}: the {PHOTON_BATH_PARAM} of '{name}' is not modelled for waves that turn the "
                             'light around: empty that table and give their bath temperature')
        table = couplings[name].table
        rate = float(table['rows'][number - 1][table['columns'].index('counter_propagating_rate')])
        partner = partners[name][number - 1]
        # a wave's own damping differs with its sense, a typed quality factor holds for both
        damped = dict(bathed['sources'])['quality_factor'] == 'damped'
        quality = partner['quality'] if damped else bathed['quality_factor']
        if not (math.isfinite(quality) and quality > 0.0):
            raise ValueError(f"{label}: the wave of '{name}' that runs against wave {number} has no quality factor > 0 "
                             f'({quality!r})')
        if partner['share'] < _LOW_SHARE:
            notes.append(f"the flow gives wave {number} of '{name}' and the one that runs the other way different "
                         f"shapes ({partner['share']:.0%} in common): which waves are listed side by side is a guess, "
                         'the light sees all of them'
                         + (f'. {WAVE_SPLITTING_PARAM} couples only the two side by side, so the lines it gives are a guess '
                            'too: use fewer vortices, or a film whose waves are further apart' if record.values.get(
                                WAVE_SPLITTING_PARAM) else ''))
        if min(quality, bathed['quality_factor']) < _LOW_QUALITY:
            notes.append(f"wave {number} of '{name}' is so strongly damped (Q = "
                         f"{min(quality, bathed['quality_factor']):.3g}) "
                         'that the bath of a slowly decaying wave used here is good only to about 1 / Q')
        heat = {field: bathed[field] for field in HEAT_FIELDS if field in bathed}
        missing = [field for field in heat if field not in partner]
        if missing:
            raise ValueError(f"{label}: the wave of '{name}' that runs against wave {number} has no "
                             f"{', '.join(missing)} (opposite_waves), while the wave with the light has: give both")
        stated = bathed.get(HEAT_STATED, False)
        for with_light, omega, own, scatter, pushed in (
                (True, bathed['omega'], bathed['quality_factor'], rate, heat),
                (False, hz_to_rad(partner['frequency']), quality, partner['rate'],
                 {field: float(partner[field]) for field in heat})):
            waves.append(RunningWaveData(name, number, with_light, omega, own, hz_to_rad(scatter),
                                         bathed['bath_temperature'], **pushed, heat_stated=stated,
                                         heating_per_photon=bathed.get(HEATING_FIELD, 0.0),
                                         steady_photons=bathed.get(STEADY_PHOTONS, 0.0)))
    return waves, notes


def _sense(wave) -> str:
    return WAVE_SENSES[0] if wave.with_light else WAVE_SENSES[1]


def _wave_text(wave) -> str:
    return f"wave {wave.mode} of '{wave.physics}' running {_sense(wave)} the light"


def heat_left_out(run, optical, waves) -> tuple:
    """(texts for a warning, texts for an info) of a drive whose light also heats what vibrates while the model says
    nothing about it: no heat force and no heat_stated on any of the `waves` (MechanicalModeData or RunningWaveData) of
    a physics. Nothing where the resonance does not absorb, or where the coupling table says how much it matters
    (tells_heat)."""
    said = {wave.physics for wave in waves if wave.heated or wave.heat_stated}
    said |= {name for name, solver in run.session.physics.items()
             if any(getattr(coupling, 'tells_heat', False)
                    and (coupling.optical_physics, coupling.optical_mode) == (optical.physics, optical.mode)
                    for coupling in getattr(solver, 'optomechanical_couplings', ()))}
    names = [name for name in dict.fromkeys(wave.physics for wave in waves) if name not in said]
    films = [name for name in names if run.session.spec.physics_by_name(name).type.startswith(_FILM_TYPES)]
    solids = [name for name in names if name not in films]
    rate, unknown = optical.absorption_rate()
    if not names or (rate is not None and rate <= _NO_ABSORPTION * optical.kappa):
        return [], []
    light = (f'how much light the resonance absorbs is not known ({unknown}). Absorbed light also heats' if rate is None
             else f'the resonance absorbs light ({rad_to_hz(rate):.4g} Hz of its linewidth), which also heats')
    warnings, infos = [], []
    if films:
        text = (f"{light} the film and the solid of '{', '.join(films)}'. That heat pushes the waves too and is left "
                'out here. In helium films below about 1 K its force is usually 10^2 to 10^3 times radiation pressure, '
                'so damping, occupation and onset hold only for a resonator that does not absorb. Add '
                f'{LIGHT_HEATING_FEATURE} to the film')
        (infos if rate is None else warnings).append(text)
    if solids:
        infos.append(f"{light} '{', '.join(solids)}'. The push of that heat on the vibrations is left out. Solids "
                     f'around an axis and 3D solids on the mesh of the light take it with {LIGHT_HEATING_FEATURE}')
    return warnings, infos


def mean_heating_notes(waves, photons, detunings) -> list:
    """A warning per physics of the `waves` (MechanicalModeData or RunningWaveData) that the photons (n_det,) at the
    detunings [rad/s] warm steadily by more than noticed_heating of its bath temperature."""
    notes = []
    for name in dict.fromkeys(wave.physics for wave in waves):
        own = [wave for wave in waves if wave.physics == name]
        if any(wave.steady_photons for wave in own):            # steady_photon_notes
            continue
        temperature, position = min(wave.bath_temperature for wave in own), int(np.argmax(photons))
        rise = max(wave.heating_per_photon for wave in own) * float(photons[position])
        if rise > noticed_heating(temperature):            # False for nan
            notes.append(heating_warning(f'the {float(photons[position]):.3g} photons of this drive (at a detuning of '
                                         f'{rad_to_hz(detunings[position]):.4g} Hz)', f"'{name}'", rise, temperature))
    return notes


def steady_photon_notes(modes, photons) -> tuple:
    """(warnings, infos) per physics whose `modes` (MechanicalModeData or RunningWaveData) already have the
    steady heat of steady_photons, where the drive has other photon numbers (n_det,), the main detuning first."""
    warnings, infos = [], []
    for name in dict.fromkeys(mode.physics for mode in modes if mode.steady_photons):
        own = [mode for mode in modes if mode.physics == name]
        steady, rise = own[0].steady_photons, max(mode.heating_per_photon for mode in own)
        noticed = noticed_heating(min(mode.bath_temperature for mode in own))
        main, away = float(photons[0]), float(np.abs(np.asarray(photons) - steady).max())
        text = f"'{name}' has the steady heat of {steady:.4g} photons (steady_photons), but this drive has "
        if abs(main - steady) * rise > noticed:            # False for nan
            warnings.append(f'{text}{main:.4g} at the main detuning, which makes it about '
                            f"{abs(main - steady) * rise:.2g} K {'warmer' if main > steady else 'colder'}: type "
                            f'steady_photons {main:.4g}')
        elif away * rise > noticed:
            infos.append(f'{text}between {float(np.min(photons)):.3g} and {float(np.max(photons)):.3g} over the '
                         f'detunings: up to {away * rise:.2g} K off, so frequency, damping and force of the heat hold '
                         'near the main detuning only')
    return warnings, infos


def held_light_notes(run, optical, photons) -> list:
    """A warning per film whose optical_deformation holds the light of the driven resonance (OpticalModeData
    `optical`) at another photon number than the drive has at the main detuning, photons[0]."""
    notes, main = [], float(photons[0])
    for name, solver in run.session.physics.items():
        for load in getattr(solver, 'optical_loads', ()):
            held = load.held_photons()
            if ((load.optical_physics, load.optical_mode) == (optical.physics, optical.mode)
                    and abs(held - main) > SAME_PHOTONS * main):
                notes.append(f"'{name}' rests under the pull of {held:.4g} photons ({load.label}), but this drive has "
                             f'{main:.4g} at the main detuning: '
                             + (f'type photon_number {main:.4g} there' if main else 'disable that feature'))
    return notes


def solve_scattering_drive(run, record, optical, couplings, detunings_of) -> None:
    """The cavity drive stage for light that `couplings` (scattering_couplings) turn around: fills the 'xy' result, the
    SCATTERING_COLUMNS of the baths, run.drive and the summary 'drive'. detunings_of(waves) -> detunings [rad/s], the
    main one first."""
    from .quantum_seam import ScatteringDriveData, power_split, scattering
    label, values = f"{CAVITY_DRIVE_FEATURE} '{record.feature}'", record.values
    problems = scattering_drive_problems(values)
    others = [other for kind in _ONE_RESONANCE_FEATURES for other in run.records_of(kind)]
    if others:
        problems.append(f"{others[0].kind} '{others[0].feature}' works on one resonance whose frequency the "
                        'motion shifts')
    if problems:
        raise ValueError(f"{label}: {'; '.join(problems)}")
    waves, notes = _running_waves(run, record, couplings)
    heated = any(wave.heated for wave in waves)
    if heated and (values.get(BACKWARD_POWER_PARAM) or values.get(MODE_SPLITTING_PARAM)):
        raise ValueError(f'{label}: {RESTING_HEAT}')
    detunings = detunings_of(waves)
    drive = ScatteringDriveData(float(values['power']), detunings, float(values.get(BACKWARD_POWER_PARAM) or 0.0),
                                *(hz_to_rad(values.get(name) or 0.0) for name in (MODE_SPLITTING_PARAM,
                                                                                  WAVE_SPLITTING_PARAM)))
    numbers = scattering(optical, waves, drive, model_check_of(run.session.domain))
    threshold = float(numbers['threshold_power'][0])
    if np.isnan(numbers['occupation'][0]).any():
        first = waves[int(np.argmin(numbers['optical_damping'][0] + np.array([wave.omega / wave.quality_factor
                                                                              for wave in waves])))]
        if threshold > float(values['power']):      # the stability test drowns in the rate of the light
            raise ValueError(f"{label}: {_wave_text(first)} is as good as undamped (Q = {first.quality_factor:.3g}), "
                             'so it has no steady noise that can be computed. Give the solid a mechanical_loss_factor, '
                             'or leave the wave out of the mechanical_bath (first_mode, n_modes)')
        raise ValueError(f"{label}: {values['power']:.4g} W is above the threshold of {threshold:.4g} W at a detuning "
                         f'of {rad_to_hz(detunings[0]):.4g} Hz: the light makes {_wave_text(first)} grow by itself '
                         '(Brillouin lasing), where the linear theory of this study ends. Lower the power below the '
                         'threshold')
    run.drive = {'record': record, 'optical': optical, 'waves': waves, 'scattering': drive}
    order = np.argsort(detunings, kind='stable')
    series = {'photon_number': numbers['photon_number'][order], 'detuning_effective': rad_to_hz(detunings[order])}
    units = {'photon_number': '1', 'detuning_effective': 'Hz', **dict(SCATTERING_SERIES)}
    series.update({name: numbers[name][order] for name, _ in SCATTERING_SERIES})
    for column, wave in enumerate(waves):
        for name, unit in SCATTERING_WAVE_SERIES:
            key = mode_series_name(f'{name}_{_sense(wave)}', wave.physics, wave.mode)
            data = numbers[name][order, column]
            series[key], units[key] = (rad_to_hz(data) if unit == 'Hz' else data), unit
    above = np.isnan(numbers['occupation']).any(axis=1)
    if above.any():
        notes.append(f'above the threshold at {int(above.sum())} of {len(detunings)} detunings (threshold_power): a '
                     'wave grows by itself there, no occupations and sidebands are given')
    turned, grating = float(numbers['turned_share'][0]), float(numbers['grating_shift'][0])
    if turned > _TURNED_SHARE:
        notes.append(f'the sidebands hold {turned:.1%} of the light in the resonator: the laser light is taken as '
                     'constant, so rates and occupations are good to about that share')
    if grating > _SEVERAL_STATES:
        notes.append(f'light from both sides presses a resting grating into the film that shifts the resonance by '
                     f'{grating:.2g} linewidths: other steady states may exist, this is the one that grows from low '
                     'power')
    if heated:
        notes.append('the heat of the absorbed light also pushes the waves: optical_damping, optical_spring and the '
                     'occupations are those of the light and its heat together, heat_damping and heat_spring are the '
                     'part of the heat')
    steady = max(wave.steady_photons for wave in waves)
    if steady:
        notes.append(f'the waves are those under the steady heat of {steady:.4g} photons (steady_photons)')
    if math.isnan(threshold):
        notes.append('threshold_power not found: no steady state leads up to it')
    left_out, infos = heat_left_out(run, optical, waves)
    photons = numbers['photon_number'] + numbers['photon_number_backward']         # both heat evenly around the axis
    notes += left_out + mean_heating_notes(waves, photons, detunings) + held_light_notes(run, optical, photons)
    for found, texts in zip((notes, infos), steady_photon_notes(waves, photons)):
        found += texts
    record.result = {
        'kind': 'xy', 'x': rad_to_hz(detunings[order]), 'x_label': 'Detuning', 'x_unit': 'Hz', 'y_label': 'Drive',
        'series': series, 'series_units': units, 'main_detuning': rad_to_hz(detunings[0]),
        'frequency': rad_to_hz(optical.omega), 'linewidth': rad_to_hz(optical.kappa),
        'external_linewidth': rad_to_hz(optical.kappa_external),
        'escape_efficiency': optical.kappa_external / optical.kappa,
        'power': drive.power, BACKWARD_POWER_PARAM: drive.backward_power,
        MODE_SPLITTING_PARAM: rad_to_hz(drive.mode_splitting),
        WAVE_SPLITTING_PARAM: rad_to_hz(drive.wave_splitting), 'port': optical.port,
        'detuning_reference': values['detuning_reference'], 'detuning_unit': values['detuning_unit'],
        'input_state': values['input_state'], 'sources': [list(item) for item in optical.sources],
        'scattering': COUNTER_PROPAGATING, 'main_threshold_power': threshold,
        'mechanical_modes': [{'physics': wave.physics, 'mode': wave.mode, 'wave': _sense(wave),
                              'frequency': rad_to_hz(wave.omega), 'scattering_rate': rad_to_hz(wave.rate),
                              'quality_factor': wave.quality_factor,
                              'lines': [list(line) for line in numbers['lines'][wave.name]]} for wave in waves],
        'uncertainty_margin': float(numbers['uncertainty_margin']),
        'commutator_residual': float(numbers['commutator_residual']), 'notes': notes + infos}
    _bath_columns(run, waves, numbers, notes)
    run.summary['drive'] = {
        'feature': record.feature, 'physics': record.physics, 'optical_mode': optical.mode,
        'frequency': rad_to_hz(optical.omega), 'linewidth': rad_to_hz(optical.kappa),
        'external_linewidth': rad_to_hz(optical.kappa_external), 'power': drive.power,
        'main_detuning': rad_to_hz(detunings[0]), 'photon_number': float(numbers['photon_number'][0]),
        'scattering': COUNTER_PROPAGATING, 'threshold_power': threshold,
        'modes': [{'physics': wave.physics, 'mode': wave.mode, 'wave': _sense(wave),
                   'optical_damping': rad_to_hz(numbers['optical_damping'][0, column]),
                   'occupation': float(numbers['occupation'][0, column])} for column, wave in enumerate(waves)]}
    powers = add_power_split(record.result, run.summary['drive'], *power_split(
        optical, numbers['photon_number'] + numbers['photon_number_backward'], optical.omega + detunings,
        drive.power + drive.backward_power), order)
    for column, wave in enumerate(waves if heated else ()):
        for name, unit in SCATTERING_HEAT_SERIES:
            key = mode_series_name(f'{name}_{_sense(wave)}', wave.physics, wave.mode)
            series[key], units[key] = rad_to_hz(numbers[name][order, column]), unit
    run.emit(LogEvent('info', f"{record.physics}: {label}: resonance {optical.mode}, kappa / 2 pi = "
                              f'{rad_to_hz(optical.kappa):.4g} Hz, P = {drive.power:.4g} W (threshold {threshold:.4g} '
                              f"W) at Delta / 2 pi = {rad_to_hz(detunings[0]):.4g} Hz: n_cav = "
                              f"{numbers['photon_number'][0]:.4g}, {powers}"
                              + ''.join(f'; {_wave_text(wave)}: optical damping '
                                        f"{rad_to_hz(numbers['optical_damping'][0, column]):.4g} Hz, n = "
                                        f"{numbers['occupation'][0, column]:.4g}"
                                        for column, wave in enumerate(waves))
                              + ''.join(f"; the uneven rim mixes {_wave_text(wave)} and its partner: lines at "
                                        + ' and '.join(f'{line[0]:.6g} Hz' for line in numbers['lines'][wave.name])
                                        for wave in waves if wave.with_light and drive.wave_splitting)))
    for level, texts in (('warning', notes), ('info', infos)):
        for note in texts:
            run.emit(LogEvent(level, f'{record.physics}: {label}: {note}'))


def _bath_columns(run, waves, numbers, notes) -> None:
    """Append SCATTERING_COLUMNS, and SCATTERING_HEAT_COLUMNS where absorbed light heats, at the main detuning to the
    bath tables (nan: scatters no driven light)."""
    columns = SCATTERING_COLUMNS + (SCATTERING_HEAT_COLUMNS if any(wave.heated for wave in waves) else ())
    place = {(wave.physics, wave.mode, _sense(wave)): column for column, wave in enumerate(waves)}
    for bath in run.records_of(MECHANICAL_BATH_FEATURE):
        table = bath.result
        table['columns'] = [*table['columns'], *(name for name, _ in columns)]
        table['units'] = [*table['units'], *(unit for _, unit in columns)]
        table['notes'] = [*table.get('notes', ()), *notes]
        for row in table['rows']:
            for sense in WAVE_SENSES:
                column = place.get((bath.physics, int(row[0]), sense))
                if column is None:
                    row.extend([math.nan] * (len(SCATTERING_COLUMNS) // 2))
                    continue
                wave = waves[column]
                row.extend([rad_to_hz(wave.omega), wave.quality_factor, rad_to_hz(wave.rate)])
                row.extend(rad_to_hz(numbers[name][0, column]) if unit == 'Hz' else float(numbers[name][0, column])
                           for name, unit in SCATTERING_WAVE_SERIES)
            for sense in WAVE_SENSES if len(columns) > len(SCATTERING_COLUMNS) else ():
                column = place.get((bath.physics, int(row[0]), sense))
                row.extend(math.nan if column is None else rad_to_hz(numbers[name][0, column])
                           for name, _ in SCATTERING_HEAT_SERIES)


def solve_sideband_spectrum(run, records) -> None:
    """Quantum stage of SIDEBAND_SPECTRUM_FEATURE: the light leaving the port both ways at the main detuning."""
    from .quantum_seam import scattered_spectra
    entries = []
    for record in records:
        run.checkpoint()
        label = f"{SIDEBAND_SPECTRUM_FEATURE} '{record.feature}'"
        if run.drive is None or 'scattering' not in run.drive or run.drive['record'].physics != record.physics:
            raise ValueError(f"{label}: no {CAVITY_DRIVE_FEATURE} on '{record.physics}' whose light waves turn around "
                             f'(optomechanical_coupling with scattering {COUNTER_PROPAGATING})')
        optical, drive = run.drive['optical'], run.drive['scattering']
        listed = bool(run.values.get('frequencies'))
        numbers = scattered_spectra(optical, run.drive['waves'], drive, run.frequencies, not listed,
                                    model_check_of(run.session.domain))
        x, lines = numbers['frequencies'], numbers['lines']
        photon = HBAR * (optical.omega + float(drive.detunings[0]))
        shown = ['backward'] + ['forward'] * any(line['direction'] == 'forward' for line in lines)
        series, units, efficiency = {}, {}, float(record.values['detection_efficiency'])
        for direction in shown:
            for side in ('red', 'blue'):
                flux = numbers['flux'][direction, side]
                for (ending, unit), data in zip(SIDEBAND_SERIES, (flux, photon * flux, 1.0 + efficiency * flux)):
                    series[f'{direction}_{side}{ending}'], units[f'{direction}_{side}{ending}'] = data, unit
        for line in lines:
            line['height_power'] = photon * line['height']
        notes, outside = [], sorted({line['distance'] for line in lines if not x[0] <= line['distance'] <= x[-1]})
        if outside:
            notes.append(f"sidebands at {', '.join(f'{value:.6g}' for value in outside)} Hz lie outside the analysis "
                         f'frequencies ({x[0]:.4g} to {x[-1]:.4g} Hz) and are not in the curves')
        if len(shown) == 1:
            notes.append('the light that goes on carries only the shot noise of the laser: with light from one side '
                         'and no splitting the waves add no sideband to it')
        record.result = {
            'kind': 'xy', 'x': x, 'x_label': 'Distance from the laser', 'x_unit': 'Hz',
            'y_label': 'Light in the sidebands',
            'series': series, 'series_units': units, 'log_x': False, 'log_y': True, 'sidebands': lines,
            'detection_efficiency': efficiency, 'port': optical.port, 'detuning': rad_to_hz(drive.detunings[0]),
            'photon_number': numbers['photon_number'], 'uncertainty_margin': float(numbers['uncertainty_margin']),
            'commutator_residual': float(numbers['commutator_residual']),
            'output_commutator_error': float(numbers['output_commutator_error']), 'notes': notes}
        back = [line for line in lines if line['direction'] == 'backward']
        entries.append({'feature': record.feature, 'sidebands': lines})
        run.emit(LogEvent('info', f"{record.physics}: {label}: backwards " + '; '.join(
            f"{line['side']} sideband at {line['distance']:.6g} Hz, {line['rate']:.4g} photons / s, "
            f"{line['height']:.4g} photons / s / Hz" for line in back)))
        for note in notes:
            level = 'warning' if outside and note is notes[0] else 'info'
            run.emit(LogEvent(level, f'{record.physics}: {label}: {note}'))
    run.summary['sidebands'] = entries
