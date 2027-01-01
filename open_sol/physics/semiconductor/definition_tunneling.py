"""Model-layer features of the non-local tunnelling of drift_diffusion (tensor meshes): nonlocal_band_to_band_tunneling
(WKB two-band Kane paths along a grid axis, lagged) and schottky_contact (thermionic emission at a metal contact with
image-force lowering and thermionic-field emission), their validation, memory items and the lagged re-solve guess;
imported by definition.py."""
import math

from ...core.constants import TENSOR_MESH
from ...core.memory_estimate import FLOAT64_BYTES, MemoryEstimate
from ...model.schema import FREQUENCY_RESPONSE_STUDY, FeatureType, Issue, Param, feature_path
from .definition_circuit import DRIVE_PARAM, VOLTAGE_DRIVEN, validate_terminal_drive
from .definition_interfaces import SILICON_RICHARDSON
from .definition_transient import feature_waveform, waveform_params
from .nonlocal_tunneling import PATH_ARRAYS, PATH_CHUNK_ENTRIES
from .tunneling import GAUSS_NODES

NONLOCAL_TUNNELING_FEATURE_TYPE = 'nonlocal_band_to_band_tunneling'
SCHOTTKY_FEATURE_TYPE = 'schottky_contact'
TUNNELING_AXES = ('x', 'y', 'z')
# lagged re-solves per solve with a lagged tunnelling term (the run-time guess; calibrate from newton_iterations)
LAGGED_RESOLVES_GUESS = 5
_DEFAULT_TUNNELING_LENGTH = 3e-8


def _path_bytes(cells, mesh, length, energies=1):
    """Host bytes of the chunked path arrays: PATH_ARRAYS float64 of at most PATH_CHUNK_ENTRIES (start cells x energies
    x 2 K half segments, K = length / the smallest cell)."""
    steps = max(1, math.ceil(float(length) / float(mesh.dx_min)))
    return PATH_ARRAYS * FLOAT64_BYTES * min(PATH_CHUNK_ENTRIES, int(cells) * energies * 2 * steps)


# ---- nonlocal_band_to_band_tunneling ----
def _apply_nonlocal(ctx, solver, feature_spec, values, selection):
    solver.set_nonlocal_tunneling(ctx.domain_mask(selection.entities), values['axis'], values['reduced_mass'],
                                  values['prefactor_scale'], values['max_length'])


def _validate_nonlocal(vctx, physics_spec, feature_spec, values):
    """The axis must exist (z only in 3D models)."""
    if values.get('axis') == 'z' and not vctx.spec.is_3d:
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      f"{NONLOCAL_TUNNELING_FEATURE_TYPE}: axis 'z' exists only in a 3D model")]
    return []


def _nonlocal_memory(values, n_selected_cells, mesh):
    return MemoryEstimate.from_items(host_items=[('non-local tunnelling path arrays (float64, chunked)',
                                                  _path_bytes(n_selected_cells, mesh, values['max_length']))])


NONLOCAL_TUNNELING_FEATURE = FeatureType(
    NONLOCAL_TUNNELING_FEATURE_TYPE, 'Non-local band-to-band tunnelling', 'domain_condition', 'domain',
    params=(Param('axis', 'choice', 'x', label='Tunnelling direction', choices=TUNNELING_AXES,
                  help='Grid axis of the straight tunnelling paths (both senses are tried from every start cell); '
                       'put it along the junction field. z only in 3D. Not normal to a mirror plane the selection '
                       'reaches (run error).',
                  tip='Direction in which electrons tunnel across the junction; choose the direction of the junction '
                      'field.'),
            Param('reduced_mass', 'float', 0.1, label='Reduced tunnelling mass', unit='1', min=0.0,
                  min_exclusive=True,
                  help='m_r / m_0 of the two-band (Kane) decay constant kappa = (2 / hbar) sqrt(m_r (E - E_v)(E_c - E) '
                       '/ E_g); typical light-hole / electron reduced masses 0.02-0.2 (InAs 0.02, Ge 0.03, Si ~0.1).',
                  tip='Effective mass that sets how fast the tunnelling probability falls across the band gap; '
                      'smaller masses tunnel more easily.'),
            Param('prefactor_scale', 'float', 1.0, label='Prefactor scale', unit='1', min=0.0,
                  help='s multiplying the rate (1 = the two-band WKB prefactor g pi / (36 h), g = 2); a fit knob for '
                       'indirect-gap materials, whose phonon-assisted rate the direct formula overestimates.',
                  tip='Multiplies the tunnelling rate; leave at 1 unless you fit measured data.'),
            Param('max_length', 'float', 2e-8, label='Longest path', unit='m', min=0.0, min_exclusive=True,
                  help='Longest tunnelling path [m]; a path not reaching the conduction band within it carries none. '
                       'Must exceed E_g / (q F) at the lowest field that matters (0.5 eV at 5e7 V/m: 10 nm); cost '
                       'grows with it (K = max_length / smallest cell per start cell).',
                  tip='Longest distance an electron may tunnel; longer paths cost more run time.')),
    summary='Electrons tunnel from the valence band to the conduction band across a strong junction field (Zener '
            'breakdown, tunnel FETs, Esaki diodes), computed along real paths through the device.',
    description='From every free semiconductor cell of the selection (a later feature takes shared cells) a straight '
                'path along the axis, in both senses, at the energy E of the cell\'s valence band edge E_v(x_i), '
                'through semiconductor cells of the selection (contacts included) up to the first point x_c where '
                'E_c(x_c) = E, within max_length. Band edges are piecewise linear per half cell (face potential from '
                'the permittivity-weighted series of the two cells, band offsets stepping at faces), and the WKB '
                'integrals of the two-band decay constant are closed forms per segment. Rate G_i = s (g pi / 36 h) '
                '|dE_v / dx|_i exp(-2 int kappa dx) / int dx / kappa x (f(eta_p,i) - f((E - E_Fn(x_c)) / kT)), f = 1 / '
                '(1 + e^x): exactly 0 at equilibrium, negative (recombination) in forward bias (Esaki current); in a '
                'uniform field exactly Kane A F^2 exp(-B / F), A = q^2 sqrt(m_r) / (18 pi hbar^2 sqrt(E_g)), B = pi '
                'sqrt(m_r) E_g^1.5 / (2 hbar q). Holes are generated at i, electrons split linearly between the two '
                'cell centres around x_c (a contact cell takes its share into its current). Lagged: the generation of '
                'each converged state is applied in a re-solve (Anderson-mixed) until it settles to 1e-6 relative, at '
                "most 40 re-solves (run error). The recombination output holds the mean of the electron and hole "
                "generation per cell. Needs band_model 'band_edges'; tensor meshes; no frequency_response (no AC "
                'derivative), no local band_to_band_tunneling on the same cells, no path normal to a mirror plane '
                'the selection reaches, paths along grid axes only.',
    apply=_apply_nonlocal, validate=_validate_nonlocal, memory_estimate=_nonlocal_memory, grids=(TENSOR_MESH,))


# ---- schottky_contact ----
def _schottky_memory(values, n_selected_cells, mesh):
    if values.get('tunneling_mass') is None:
        return MemoryEstimate()
    return MemoryEstimate.from_items(host_items=[('thermionic-field path arrays (float64, chunked)',
                                                  _path_bytes(n_selected_cells, mesh, values['tunneling_length'],
                                                              GAUSS_NODES))])


def _validate_schottky(vctx, physics_spec, feature_spec, values):
    issues = list(validate_terminal_drive(vctx, physics_spec, feature_spec, values))
    if values['tunneling_mass'] is not None and not (values['field_emission_mass_n'] is None
                                                     and values['field_emission_mass_p'] is None):
        issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                            'tunneling_mass and field_emission_mass_n / _p describe tunnelling through the same '
                            'barrier: give the first for a thin barrier of a doped semiconductor, the others for an '
                            'insulator in a strong field'))
    return issues


def schottky_feature(contact_result, ac_voltage_param):
    """The schottky_contact FeatureType (the table result and AC drive parameter of ohmic_contact, from definition)."""

    def apply(ctx, solver, feature_spec, values, selection):
        circuit = values['drive'] == 'circuit'
        waveform, voltage = feature_waveform(ctx, values, 'voltage')   # transient voltage shape (as ohmic_contact)
        region = solver.add_schottky_contact(feature_spec.name, ctx.domain_mask(selection.entities), voltage,
                                             values['barrier_height'], values['richardson_n'], values['richardson_p'],
                                             bool(values['image_force_lowering']), values['tunneling_mass'],
                                             values['tunneling_length'], values['ac_voltage'], waveform, circuit,
                                             values['optical_permittivity'], values['field_emission_mass_n'],
                                             values['field_emission_mass_p'])
        if not circuit:
            ctx.follow_parameters(feature_spec.params, values, ('voltage',),
                                  lambda voltage: solver.set_contact_voltage(region, voltage), solver,
                                  f"feature '{feature_spec.name}'")
        return region

    return FeatureType(
        SCHOTTKY_FEATURE_TYPE, 'Schottky contact', 'domain_condition', 'domain',
        params=(DRIVE_PARAM,
                Param('voltage', 'float', 0.0, label='Voltage', unit='V', follows_parameters=True,
                      time_dependent=True, visible_if=VOLTAGE_DRIVEN,
                      help='Applied metal voltage (metal Fermi level at -voltage in energy); n-type forward bias is '
                           'positive. Follows reuse_build; may be an expression of time t (the waveform base).',
                      tip='Voltage applied to the metal contact.'),
                ac_voltage_param,
                Param('barrier_height', 'float', 0.6, label='Barrier height', unit='eV', min=0.0, min_exclusive=True,
                      help='Phi_B = E_c - E_F at the metal (electron barrier; the hole barrier is E_g - Phi_B, must be '
                           "> 0 unless model_check is 'warning'): e.g. Al on n-Si ~0.7, PtSi ~0.85, Ti ~0.5. Insulator "
                           'or polymer (as a material with a small n_intrinsic): metal work function - electron '
                           'affinity, unless interface states fix it.',
                      tip='Energy step electrons must climb to leave the metal into the semiconductor.'),
                Param('richardson_n', 'float', SILICON_RICHARDSON[0], label='Electron Richardson constant',
                      unit='A/(m^2 K^2)', min=0.0, min_exclusive=True,
                      help='A*_n of the thermionic flux v = A* T^2 / (q N_c) at the contact; silicon 1.12e6.',
                      tip='Richardson constant of the electrons; sets how fast they cross the barrier.'),
                Param('richardson_p', 'float', SILICON_RICHARDSON[1], label='Hole Richardson constant',
                      unit='A/(m^2 K^2)', min=0.0, min_exclusive=True,
                      help='A*_p (N_v of the contact cells); silicon 3.2e5.',
                      tip='Richardson constant of the holes.'),
                Param('image_force_lowering', 'bool', False, label='Image-force lowering',
                      help='Lower each carrier barrier by dPhi = sqrt(q E / (4 pi eps)), E the field at the contact '
                           'face where it supports that barrier (exact in Newton; both flux directions: no current at '
                           'equilibrium); turns a flat reverse current into a rising one (Schottky emission of '
                           'insulators). The first free cell centre must lie beyond 2 x the barrier top, sqrt(q / (4 '
                           'pi eps E)) (8 nm at 1e7 V/m, eps 2): run warning below.',
                      tip='Lets the barrier shrink in a strong field, so the reverse current grows with voltage.'),
                Param('tunneling_mass', 'float', None, label='Tunnelling mass', unit='1', min=0.0,
                      min_exclusive=True, optional=True,
                      help='m* / m_0 of thermionic-field emission (empty = off): the thermionic flux times (1 + '
                           'delta), delta = int T(E) exp((E_top - E) / kT) dE / kT below the barrier top, T the WKB '
                           'transmission through the band edge from the contact along the face normal (one-band '
                           'sqrt(2 m (E_c - E)) / hbar, holes likewise in E_v), down to the lowest band edge on the path '
                           'or the metal Fermi level (Boltzmann supply only above it: no field emission from the '
                           'Fermi sea, run warning when that cut-off matters). Silicon electrons ~0.26-0.3. Lagged: '
                           'not in a transient or frequency_response. For the field emission into an insulator see '
                           'field_emission_mass_n.',
                      tip='Effective mass for tunnelling through a thin barrier (heavily doped semiconductor); leave '
                          'empty to ignore tunnelling.'),
                Param('tunneling_length', 'float', _DEFAULT_TUNNELING_LENGTH, label='Longest tunnelling path',
                      unit='m', min=0.0, min_exclusive=True,
                      help='Longest path of the thermionic-field transmission [m] (cells beyond it, an insulator, '
                           'another contact or the window edge end the path; energies whose path does not leave '
                           'the barrier within it carry none). About the depletion width.',
                      tip='Longest distance carriers may tunnel through the barrier.'))
        + waveform_params('voltage', 'V', 'contact voltage', VOLTAGE_DRIVEN)
        + (Param('optical_permittivity', 'float', None, optional=True, label='Optical permittivity', unit='1', min=1.0,
                 visible_if=(('image_force_lowering', (True,)),),
                 help='Relative permittivity of the image force at optical frequencies (refractive index squared); empty: '
                      'the static eps_dc.',
                 tip='Square of the refractive index, for carriers that cross the barrier faster than the lattice '
                     'follows. Empty uses the static permittivity.'),
           Param('field_emission_mass_n', 'float', None, optional=True, label='Field emission mass, electrons', unit='1',
                 min=0.0, min_exclusive=True,
                 help='m* / m_0 of Fowler-Nordheim emission of electrons from the metal Fermi level through the '
                      'triangular barrier Phi_B (empty = off): J = q^3 m_0 / (8 pi h m* Phi_B) E^2 exp(-8 pi sqrt(2 m*) '
                      'Phi_B^1.5 / (3 q h E)), E the field at the contact face, added to the thermionic current (zero '
                      'temperature formula, Phi_B without the image force). Silicon dioxide ~0.4-0.5.',
                 tip='Effective mass of electrons that tunnel from the metal into an insulator in a strong field. Empty: '
                     'no field emission.'),
           Param('field_emission_mass_p', 'float', None, optional=True, label='Field emission mass, holes', unit='1',
                 min=0.0, min_exclusive=True,
                 help='The same for holes over their barrier E_g - Phi_B.',
                 tip='The same for holes that enter the valence band.')),
        result_kind='table',
        summary='Turns the selected semiconductor cells into a metal-semiconductor (Schottky) contact with a barrier: '
                'rectifying currents by thermionic emission, optionally with barrier lowering and tunnelling. Also the '
                'electrode that injects charge into an insulator or polymer.',
        description='Holds every selected semiconductor cell at the equilibrium of a metal with barrier Phi_B (E_c - '
                    'E_F = Phi_B: n = N_c F(-Phi_B / kT), V = -Phi_B - V_T theta_n) shifted by the voltage, the '
                    'interface at the held cell centres; on every face to a free semiconductor cell the current is '
                    'the thermionic-emission flux F = v (n_s - n_held) per carrier instead of Scharfetter-Gummel, v '
                    '= A* T^2 / (q N_c) of the held cell (holes A*_p, N_v, barrier E_g - Phi_B), n_s the free cell '
                    'density over the potential step (exact Newton Jacobian): J = A* T^2 exp(-Phi_B / kT) '
                    '(exp(V / V_T) - 1) when the bulk resistance is small. image_force_lowering multiplies v by exp(dPhi '
                    '/ V_T) and field_emission_mass_n / _p add the Fowler-Nordheim current, both functions of the field '
                    'at the face (exact Jacobian, every study). tunneling_mass multiplies v by 1 + delta, lagged '
                    "(re-solved, Anderson-mixed, until ln factor changes < 1e-7): no frequency_response, no time_stepping "
                    "'transient', not with field emission. Needs band_model 'band_edges'; tensor meshes; "
                    'a later contact or gate takes shared cells. No spike at heterointerfaces. Charge injection into '
                    'insulators and polymers: a material with a small n_intrinsic > 0, its band_gap, N_c and N_v; a '
                    'contact that supplies any current (Ohmic, space-charge-limited) has a low barrier (or a doped '
                    'layer under an ohmic_contact). Result as ohmic_contact (table, current_<name> '
                    "scalar). A coupled lattice temperature (heat): Phi_B is a constant energy, the metal has the "
                    'temperature of the held cell, and each flux direction A* T^2 exp(-(E_top - E_F) / kT) the one of '
                    'the side it leaves (barrier factors: the held cell). '
                    "time_stepping 'transient': the voltage follows its waveform (as ohmic_contact). drive 'circuit': the "
                    'voltage comes from the external_circuit (as ohmic_contact).',
        apply=apply, result=contact_result, validate=_validate_schottky, memory_estimate=_schottky_memory,
        grids=(TENSOR_MESH,))


# ---- physics-level rules (definition._validate_physics, estimates) ----
def lagged_tunneling(physics_spec) -> bool:
    """Whether an enabled feature adds a lagged tunnelling term (non-local band-to-band; a Schottky contact with a
    tunnelling mass)."""
    for feature in physics_spec.features:
        if not feature.enabled:
            continue
        if feature.type == NONLOCAL_TUNNELING_FEATURE_TYPE:
            return True
        params = feature.params if isinstance(feature.params, dict) else {}
        if feature.type == SCHOTTKY_FEATURE_TYPE and params.get('tunneling_mass') is not None:
            return True
    return False


def tunneling_issues(vctx, physics_spec, settings_values, path, band_edges):
    """band_model band_edges for schottky_contact / nonlocal_band_to_band_tunneling (band_edges: its setting value);
    no frequency_response solve with a lagged tunnelling term (no derivative of the lagged terms in the AC Jacobian)."""
    types = {feature.type for feature in physics_spec.features if feature.enabled}
    used = sorted(types & {SCHOTTKY_FEATURE_TYPE, NONLOCAL_TUNNELING_FEATURE_TYPE})
    issues = []
    if used and settings_values['band_model'] != band_edges:
        issues.append(Issue('error', path, f"{' and '.join(used)} need the setting band_model 'band_edges' (the band "
                                           'edges of each material set the barriers and paths)'))
    if (vctx.study_type == FREQUENCY_RESPONSE_STUDY and vctx.spec.study.solves(physics_spec.name)
            and lagged_tunneling(physics_spec)):
        issues.append(Issue('error', path, f'the {FREQUENCY_RESPONSE_STUDY} study linearises {physics_spec.name}, but '
                                           'non-local tunnelling and the tunneling_mass of a schottky_contact are '
                                           'lagged (no derivative in the AC Jacobian): disable them for the AC '
                                           'analysis'))
    return issues
