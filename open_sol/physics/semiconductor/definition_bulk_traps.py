"""Model-layer feature bulk_traps of drift_diffusion (bulk_traps, surface_states.Traps): parameters, validation and the
counts of the estimates; imported by definition.py."""
import math

from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT32_BYTES, FLOAT64_BYTES, MemoryEstimate
from ...model.definition_helpers import evaluates_to, merged_materials
from ...model.schema import FREQUENCY_RESPONSE_STUDY, FeatureType, Issue, Param, feature_path, resolve_values
from .bulk_traps import (BULK_DISTRIBUTIONS, BULK_TRAPS, CONDUCTION_BAND, EQUILIBRIUM_FILLING, EXPONENTIAL, GAUSSIAN,
                         GIVEN_FILLING, INITIAL_FILLINGS, INTRINSIC_LEVEL, LEVEL_REFERENCES, SINGLE_LEVEL,
                         UNIFORM, VALENCE_BAND, level_count, trap_field_names)
from .carrier_models import BAND_EDGES
from .definition_geiger import has_geiger_mode
from .definition_transient import (constant_waveform, feature_waveform, is_transient, validate_waveform,
                                   waveform_params)
from .drift_diffusion import thermal_voltage
from .surface_states import ACCEPTOR, DONOR

_GRIDS = (TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH)
_SECTIONS, _COEFFICIENTS = 'cross_sections', 'coefficients'
_POINTED = (('distribution', (SINGLE_LEVEL, EXPONENTIAL, GAUSSIAN)),)
_SPREAD, _RANGE = (('distribution', (EXPONENTIAL, GAUSSIAN)),), (('distribution', (UNIFORM,)),)
_BY_SECTION, _BY_COEFFICIENT = (('capture_input', (_SECTIONS,)),), (('capture_input', (_COEFFICIENTS,)),)
_LIT, _RELEASED = (('light', (True,)),), (('field_release', (True,)),)
# float64 arrays per trap entry (one energy level in one control volume), counted in surface_states: kept by Traps
# (order, site, owner, weight, E_t / kT, n_1, p_1, density, c_n, c_p, level offset, filling) and the core (occupation,
# its rate); at work in exchange + captures (n, p, a, b, e, d, X, their sum, f, 1 - f, U_n, U_p, two drifts, six slopes)
_KEPT_ARRAYS, _WORK_ARRAYS = 14, 20
_LIGHT_ARRAYS = 4      # photon rates kept, added emission at work
_RELEASE_ARRAYS = 14   # slope and limit kept; field, lowering, gain, factor, added emission, slopes and their sums
_HISTORY_ARRAYS = 8    # transient: occupation and rate of three points, two stage sums
# field release, per site of the mesh at work: gradient (+ the dimensions), |E| twice, 3 slopes by |E| twice; per
# face: the kept data of site_field_faces (grid: face, axis, two weights; elements: face, two vectors) and at work the
# step of u and two projections (the slopes per face are block values: FIELD_RELEASE_COO_PER_FACE)
_FIELD_ARRAYS_PER_SITE, _FIELD_KEPT_ON_GRID, _FIELD_WORK_PER_FACE = 8, 4, 3
TRAP_NUMPY_CALLS = 90   # of Traps.evaluate per Newton iteration, every feature in one pass
FIELD_RELEASE_COO_PER_FACE = 12   # drift_diffusion._FIELD_RELEASE_BLOCKS: no new CSR entry


def bulk_trap_features(physics_spec) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == BULK_TRAPS]


def releases_by_field(physics_spec) -> bool:
    return any(isinstance(feature.params, dict) and feature.params.get('field_release')
               for feature in bulk_trap_features(physics_spec))


def _capture(values) -> tuple:
    """(c_n, c_p) [m^3/s] of the chosen input."""
    if values['capture_input'] == _SECTIONS:
        speed = values['thermal_velocity']
        return values['cross_section_n'] * speed, values['cross_section_p'] * speed
    return values['capture_n'], values['capture_p']


def _solver_values(values) -> dict:
    """surface_states.SurfaceFeature values of the feature without its light."""
    capture_n, capture_p = _capture(values)
    return {**{name: values[name] for name in ('density', 'trap_type', 'distribution', 'level_reference', 'level',
                                               'width', 'lower', 'upper')},
            'capture_n': capture_n, 'capture_p': capture_p,
            'filling': values['filling'] if values['initial_filling'] == GIVEN_FILLING else None,
            'release_permittivity': values['optical_permittivity'] if values['field_release'] else None}


def _apply(ctx, solver, feature_spec, values, selection):
    missing = _missing(values)
    if missing:
        raise ValueError(f"bulk_traps '{feature_spec.name}' needs {', '.join(missing)}")
    mask, light = ctx.domain_mask(selection.entities), None
    if values['light']:
        waveform, factor = feature_waveform(ctx, values, 'light_factor')
        light = (values['photo_ionization_cross_section_n'], values['photo_ionization_cross_section_p'],
                 ctx.eval_field(values['light_intensity'], mask=mask), values['light_wavelength'],
                 constant_waveform(factor) if waveform is None else waveform)
    handle = solver.add_bulk_traps(feature_spec.name, mask, _solver_values(values), light)
    ctx.follow_parameters(feature_spec.params, values, ('density',),
                          lambda density: solver.set_surface(handle, density=density), solver,
                          f"feature '{feature_spec.name}'")
    return handle


def _missing(values) -> list:
    """Names of the values the choices need and that are empty (no value of a material is assumed)."""
    needed = {SINGLE_LEVEL: ('level',), EXPONENTIAL: ('level', 'width'), GAUSSIAN: ('level', 'width'),
              UNIFORM: ('lower', 'upper')}[values['distribution']]
    needed += (('cross_section_n', 'cross_section_p', 'thermal_velocity') if values['capture_input'] == _SECTIONS
               else ('capture_n', 'capture_p'))
    if values['initial_filling'] == GIVEN_FILLING:
        needed += ('filling',)
    if values['light']:
        needed += ('light_intensity', 'light_wavelength')
    if values['field_release']:
        needed += ('optical_permittivity',)
    return [name for name in needed if values[name] is None]


def _validate(vctx, physics_spec, feature_spec, values):
    path, issues = feature_path(physics_spec, feature_spec), validate_waveform(vctx, physics_spec, feature_spec, values)

    def error(text):
        issues.append(Issue('error', path, text))

    missing = _missing(values)
    if missing:
        error(f"bulk_traps needs {', '.join(missing)} (no value is assumed for a material)")
        return issues
    if values['distribution'] == UNIFORM and not values['lower'] < values['upper']:
        error('bulk_traps needs lower < upper (the energy range of the traps)')
    if values['distribution'] == EXPONENTIAL and values['level_reference'] == INTRINSIC_LEVEL:
        error('an exponential tail starts at a band edge and runs into the gap: set level_reference to '
              'conduction_band or valence_band')
    if max(_capture(values)) <= 0.0:
        error('bulk_traps needs a capture of electrons or holes > 0 (both are 0)')
    if values['light'] and not any((values['photo_ionization_cross_section_n'],
                                    values['photo_ionization_cross_section_p'])):
        error('light on the traps needs a photo-ionisation cross section > 0 of electrons or holes')
    settings = vctx.values(vctx.registry.physics_type(physics_spec.type).settings, physics_spec.settings)
    if settings is None:   # reported at the physics
        return issues
    if settings['band_model'] != BAND_EDGES and (values['level_reference'] != INTRINSIC_LEVEL
                                                 or values['field_release']):
        issues.extend(_density_of_states_issues(vctx, path))
    if values['field_release']:
        if vctx.study_type == FREQUENCY_RESPONSE_STUDY:
            error('a frequency_response study has no field-assisted release: switch field_release off, or use '
                  "time_stepping 'transient' with a small voltage step")
    if values['initial_filling'] == GIVEN_FILLING and not is_transient(settings, vctx.study_type):
        issues.append(Issue('warning', path, 'initial_filling given acts at the start of a time_dependent study with '
                                             "time_stepping 'transient' only: here the traps are in steady state"))
    if has_geiger_mode(physics_spec) and (values['light'] or values['field_release']):
        error('geiger_mode counts the thermal emission of bulk_traps only: switch off light and field_release')
    return issues


def _density_of_states_issues(vctx, path) -> list:
    """Errors for a semiconductor material without N_c, N_v (a level measured from a band edge, field_release)."""
    issues = []
    for material, properties, _ in merged_materials(vctx):
        if properties is None or not evaluates_to(properties.get('n_intrinsic'), vctx.parameters,
                                                  lambda value: value > 0.0):
            continue
        missing = [name for name in ('dos_conduction', 'dos_valence') if properties.get(name) is None]
        if missing:
            issues.append(Issue('error', path, f"bulk_traps with a level from a band edge or field_release needs "
                                               f"{', '.join(missing)} of material '{material.name}' (or "
                                               'level_reference intrinsic_level)'))
    return issues


# ---- estimates ----
def _levels(values, temperature) -> int:
    span = values['upper'] - values['lower'] if values['distribution'] == UNIFORM else 0.0
    return level_count(values['distribution'], max(span, 0.0), values['width'] or 0.0, thermal_voltage(temperature))


def _memory(values, n_selected_cells, mesh, context):
    """One entry per energy level and selected cell (element meshes: node), the fields shown."""
    if _missing(values):   # reported by validation
        return MemoryEstimate()
    physics_spec = context.physics_spec
    settings = resolve_values(context.registry.physics_type(physics_spec.type).settings, physics_spec.settings,
                              context.parameters)
    sites = int(n_selected_cells)
    if mesh.kind != TENSOR_MESH:
        sites = math.ceil(sites * mesh.n_nodes / mesh.n_elements)
    arrays = _KEPT_ARRAYS + _WORK_ARRAYS + bool(values['light']) * _LIGHT_ARRAYS
    arrays += bool(values['field_release']) * _RELEASE_ARRAYS
    arrays += is_transient(settings, context.spec.study.type) * _HISTORY_ARRAYS
    entries = _levels(values, settings['temperature']) * sites
    items = [('trap levels of the cells (float64)', arrays * FLOAT64_BYTES * entries)]
    if values['field_release']:
        dimensions = 3 if context.spec.is_3d else 2
        if mesh.kind == TENSOR_MESH:
            faces, kept = dimensions * sites, _FIELD_KEPT_ON_GRID
        else:
            faces, kept = math.ceil(sites * mesh.n_edges / mesh.n_nodes), 1 + 2 * dimensions
        items.append(('field at the traps (float64)', FLOAT64_BYTES * (
            (dimensions + _FIELD_ARRAYS_PER_SITE) * sites + (kept + _FIELD_WORK_PER_FACE) * faces)))
    return MemoryEstimate.from_items(host_items=items)


def trap_field_items(physics_spec, cells) -> list:
    """Device items of the result fields of the bulk_traps features."""
    names = trap_field_names(len(bulk_trap_features(physics_spec)))
    return ([('trapped charge and trap filling fields (float32)', len(names) * FLOAT32_BYTES * int(cells))] if names
            else [])


# ---- feature ----
_ENERGY_HELP = ('level_reference conduction_band: depth below E_c (positive = inside the gap); valence_band: height '
                'above E_v (positive = inside the gap); intrinsic_level: from the intrinsic level, positive towards E_c.')
_ENERGY_TIP = "Counted from the energy chosen in 'Energy counted from'."
_WHICH = ('Which trap feature: material lifetime_n / lifetime_p = carriers recombine in the volume, no charge is kept '
          '(enough for the current of a doped device); interface_traps = charge and recombination at the surface to an '
          'insulator; bulk_traps = charge kept in the volume (trap-limited currents in insulators and polymers, '
          'semi-insulating crystals, deep levels, charging by injection or light); a crystal whose carriers live far '
          'shorter than the charge takes to build up (lithium niobate under light, over minutes to years) is cheaper '
          'in the electric physics electric_currents_transient (material trap_density), which does not resolve the free '
          'carriers. ')
BULK_TRAP_FEATURE = FeatureType(
    BULK_TRAPS, 'Bulk traps', 'domain_condition', 'domain',
    params=(
        Param('density', 'float', label='Trap density', unit='1/m^3', min=0.0, follows_parameters=True,
              help='Traps per volume N_t, all levels of the distribution together (1e21 1/m^3 = 1e15 cm^-3).',
              tip='Number of traps per cubic metre of material.'),
        Param('trap_type', 'choice', ACCEPTOR, choices=(ACCEPTOR, DONOR), label='Charge type',
              choice_labels=((ACCEPTOR, 'Acceptor: negative when filled'), (DONOR, 'Donor: positive when empty')),
              help='acceptor: neutral when empty, -q when it holds an electron (electron traps); donor: +q when empty, '
                   'neutral when it holds an electron (hole traps).',
              tip='Which charge the trap carries. A trap that catches electrons from injection is an acceptor; one that '
                  'catches holes is a donor.'),
        Param('distribution', 'choice', SINGLE_LEVEL, choices=BULK_DISTRIBUTIONS, label='Energy distribution',
              choice_labels=((SINGLE_LEVEL, 'One energy'), (UNIFORM, 'Even over a range'),
                             (EXPONENTIAL, 'Exponential tail from a band'), (GAUSSIAN, 'Bell curve')),
              help='single_level: all at level; uniform: even from lower to upper; exponential: density / width x '
                   'exp(-(E - level) / width) from level (0 = the band edge) into the gap, cut at 12 widths; gaussian: '
                   'mean level, standard deviation width, cut at 4. Summed over steps of at most 1.5 kT (one entry per '
                   'step and cell).',
              tip='One sharp trap energy (point defects), or traps spread over energies as in polymers and glasses.'),
        Param('level_reference', 'choice', CONDUCTION_BAND, choices=LEVEL_REFERENCES, label='Energy counted from',
              choice_labels=((INTRINSIC_LEVEL, 'Middle of the gap'), (CONDUCTION_BAND, 'Conduction band, downwards'),
                             (VALENCE_BAND, 'Valence band, upwards')),
              help=_ENERGY_HELP + ' The band edges need dos_conduction and dos_valence of the material: n_1 = N_c '
                                  'exp(-depth / kT), p_1 = n_i^2 / n_1 (valence_band alike), so with a lattice '
                                  'temperature the emission follows kT. intrinsic_level: n_1 = n_i exp(E / kT).',
              tip='Where the trap energies start. Measured trap depths are usually given from the nearer band.'),
        Param('level', 'float', None, optional=True, label='Trap level', unit='eV', visible_if=_POINTED,
              help='Energy of the traps; exponential: where the tail starts; gaussian: the mean. ' + _ENERGY_HELP,
              tip='Energy of the traps. ' + _ENERGY_TIP),
        Param('width', 'float', None, optional=True, label='Energy width', unit='eV', min=0.0, min_exclusive=True,
              visible_if=_SPREAD, help='Decay energy of the exponential tail, standard deviation of the gaussian.',
              tip='How far the trap energies spread.'),
        Param('lower', 'float', None, optional=True, label='Lowest energy', unit='eV', visible_if=_RANGE,
              help='Start of the uniform range. ' + _ENERGY_HELP, tip='Start of the energy range. ' + _ENERGY_TIP),
        Param('upper', 'float', None, optional=True, label='Highest energy', unit='eV', visible_if=_RANGE,
              help='End of the uniform range (> lower). ' + _ENERGY_HELP, tip='End of the energy range. ' + _ENERGY_TIP),
        Param('capture_input', 'choice', _SECTIONS, choices=(_SECTIONS, _COEFFICIENTS), label='Capture given as',
              choice_labels=((_SECTIONS, 'Cross sections'), (_COEFFICIENTS, 'Capture coefficients')),
              help='cross_sections: c = cross section x thermal_velocity (kept constant with the temperature); '
                   'coefficients: c_n, c_p directly.',
              tip='How you know the speed of capture: as an area the trap offers, or as a rate coefficient.'),
        Param('cross_section_n', 'float', None, optional=True, label='Electron capture cross section', unit='m^2',
              min=0.0, visible_if=_BY_SECTION,
              help='sigma_n (1e-19 m^2 = 1e-15 cm^2); 0: the traps exchange no electrons with the conduction band.',
              tip='Area within which a trap catches a passing electron.'),
        Param('cross_section_p', 'float', None, optional=True, label='Hole capture cross section', unit='m^2', min=0.0,
              visible_if=_BY_SECTION, help='sigma_p; 0: no holes are captured or released (no recombination).',
              tip='Area within which a trap catches a passing hole.'),
        Param('thermal_velocity', 'float', None, optional=True, label='Thermal velocity', unit='m/s', min=0.0,
              min_exclusive=True, visible_if=_BY_SECTION, help='v_th of both carriers (order 1e5 m/s at 300 K).',
              tip='Mean thermal speed of the carriers.'),
        Param('capture_n', 'float', None, optional=True, label='Electron capture coefficient', unit='m^3/s', min=0.0,
              visible_if=_BY_COEFFICIENT, help='c_n: capture rate = c_n n per empty trap; 0: none.',
              tip='Rate at which an empty trap catches electrons, per electron density.'),
        Param('capture_p', 'float', None, optional=True, label='Hole capture coefficient', unit='m^3/s', min=0.0,
              visible_if=_BY_COEFFICIENT, help='c_p: capture rate = c_p p per filled trap; 0: none.',
              tip='Rate at which a filled trap catches holes, per hole density.'),
        Param('initial_filling', 'choice', EQUILIBRIUM_FILLING, choices=INITIAL_FILLINGS, label='Filling at the start',
              choice_labels=((EQUILIBRIUM_FILLING, 'Settled'), (GIVEN_FILLING, 'Given fraction')),
              help="Start of a time_stepping 'transient' run. equilibrium: the steady state of the start voltages and "
                   'light; given: every level holds electrons to the fraction filling, the carriers settled around that '
                   'charge. Steady states do not depend on it.',
              tip='Filling of the traps when a run in time starts: settled, or a fraction you give (charged before).'),
        Param('filling', 'float', None, optional=True, label='Filled fraction', unit='1', min=0.0, max=1.0,
              visible_if=(('initial_filling', (GIVEN_FILLING,)),),
              help='Share of the traps that hold an electron at the start (donor: 1 = neutral, 0 = all positive).',
              tip='Share of the traps that hold an electron at the start.'),
        Param('light', 'bool', False, label='Light empties the traps',
              help='Photo-ionisation: electrons leave filled traps to the conduction band at sigma_photo_n x photon flux '
                   'and enter empty ones from the valence band at sigma_photo_p x photon flux, flux = light_intensity x '
                   'light_wavelength / (h c). The light itself is given, it is not absorbed here.',
              tip='Switch on for light that lifts carriers out of the traps.'),
        Param('photo_ionization_cross_section_n', 'float', 0.0, label='Photo-ionisation cross section, electrons',
              unit='m^2', min=0.0, visible_if=_LIT, help='Filled trap -> electron in the conduction band, at '
                                                         'light_wavelength.',
              tip='Area within which a photon frees the electron of a filled trap.'),
        Param('photo_ionization_cross_section_p', 'float', 0.0, label='Photo-ionisation cross section, holes',
              unit='m^2', min=0.0, visible_if=_LIT, help='Empty trap -> hole in the valence band, at light_wavelength.',
              tip='Area within which a photon frees the hole of an empty trap.'),
        Param('light_intensity', 'float', None, optional=True, label='Light intensity', unit='W/m^2', min=0.0,
              field_dependent=True, visible_if=_LIT, help='Intensity in the material; may depend on the position.',
              tip='Power of the light per area inside the material. May be an expression of the position, for example '
                  'for a focused beam or a fading depth.'),
        Param('light_wavelength', 'float', None, optional=True, label='Wavelength', unit='m', min=0.0,
              min_exclusive=True, visible_if=_LIT, help='Vacuum wavelength: photon energy h c / wavelength.',
              tip='Wavelength of the light in vacuum.'),
        Param('light_factor', 'float', 1.0, label='Light factor', unit='1', min=0.0, time_dependent=True,
              visible_if=_LIT, help='Factor on light_intensity; may be an expression of time t (the waveform base).',
              tip='Multiplies the intensity; use it with the waveform to switch the light.'),
        Param('field_release', 'bool', False, label='Field helps the release',
              help='Poole-Frenkel: the thermal emission of electrons from donors and of holes from acceptors (the '
                   'carrier leaves an opposite charge) x exp(beta sqrt(F) / kT), beta = sqrt(q / (pi eps0 '
                   'optical_permittivity)), at most down to the band edge. F: on rectangular cells from the '
                   'central difference of V, on triangles and tetrahedra the mean field of the semiconductor elements '
                   'around the node. Not in frequency_response; a trap in a built-in field then keeps a small exchange '
                   'at zero bias.',
              tip='A strong electric field lowers the barrier that holds a carrier in its trap. It acts on traps that '
                  'are charged when the carrier has left: electrons in donors, holes in acceptors.'),
        Param('optical_permittivity', 'float', None, optional=True, label='Optical permittivity', unit='1', min=1.0,
              visible_if=_RELEASED, help='Relative permittivity at optical frequencies (refractive index squared): the '
                                         'carrier leaves too fast for the lattice.',
              tip='Square of the refractive index.'))
    + waveform_params('light_factor', '1', 'light factor', _LIT),
    summary='Traps in the volume of a semiconductor or insulator that catch electrons and holes, hold them for a long '
            'time and charge the material; light, heat or a strong field can empty them.',
    description=_WHICH
    + 'Each level captures electrons at N_t c_n (n (1 - f) - n_1 f) and holes at N_t c_p (p f - p_1 (1 - f)) per volume '
      '(n_1, p_1 with the Fermi-Dirac degeneracy factors; + light and field terms), f the share filled with electrons. '
      'Charge q N_t (1 - f) (donor) or -q N_t f (acceptor) in the Poisson equation. Steady state: both rates equal '
      "(Shockley-Read-Hall through the level). time_stepping 'transient' integrates N_t df/dt with its error in the "
      'step control, so the steps grow over the slow relaxation (raise time_step, the largest step, for it). '
      'frequency_response: the occupation follows with its delay. Several features add up. Insulators: give the '
      'material a small n_intrinsic (> 0) to make it a wide-gap semiconductor; cells with n_intrinsic 0 hold no traps. '
      'Contact cells hold none either. Output fields trapped_charge (C/m^3, all features; a part of the output '
      'space_charge), trapped_charge_<k>, trap_filling_<k> of the k-th feature (the first 4); scalars '
      'trapped_charge_<feature> (C/m; C axisymmetric or 3D) and trap_current_<feature> (q x electrons captured per '
      'second). Not with quantum_correction.',
    apply=_apply, validate=_validate, memory_estimate=_memory, memory_estimate_context=True, grids=_GRIDS)
