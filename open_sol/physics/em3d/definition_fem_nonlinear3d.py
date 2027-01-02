"""Model features of em_fdfd_3d on tetrahedra for nonlinear optics (frequency_domain): 'chi2_medium' / 'chi3_medium'
(bulk chi(2) / chi(3) of the selected objects, the 2D nlfd tensor conventions and crystal classes),
'harmonic_generation' (undepleted, fem_nonlinear3d: after every pump wavelength the polarisation of a pump column is
solved at 2 omega / 3 omega with the same ports) and 'nonlinear_mixing' (coupled, fem_mixing3d: depleted SHG / THG,
SFG / DFG, Kerr SPM / XPM / TPA with power sweeps); params, applies, results, validation and memory / time estimates;
definition_fdfd3d appends NONLINEAR_FEATURES."""
import math
from dataclasses import replace

import numpy as np

from ...core.constants import C0, FACES_3D, TETRAHEDRON_MESH
from ...core.memory_estimate import COMPLEX128_BYTES, MemoryEstimate
from ...core.wavelengths import wavelength_label
from ...model.schema import FREQUENCY_DOMAIN_STUDY, FeatureType, Issue, Param, feature_path, resolve_values
from ...model.varied_values import stays_idle
from ..em.definition_common import object_result
from ..em.library_nonlinear import (MATERIAL_CHOICE, check_library_data, validated_library_values, with_library_chi2,
                                    with_library_chi3)
from ..nlfd.depletion import depletion_text
from ..nlfd.iteration import GMRES_RESTART, ITERATION_METHODS, NEWTON_BUFFERS
from ..nlfd.media_params import (CHI3_RATIOS, CLASS_CHOICES, CLASS_FROM_MATERIAL_HELP, CLASS_LABELS, ORIENTED,
                                 STRENGTH_FROM_MATERIAL_HELP, STRENGTH_LABELS, TENSOR_CHOICES, TENSOR_GENERAL_HELP,
                                 TENSOR_LABELS, chi3_in_crystal_axes)
from ..nlfd.mixing import MediumTensor, build_mixing_table, describe_mixing
from ..nlfd.tensors import (CRYSTAL_CLASSES, CUT_ROTATIONS, chi2_from_voigt, chi3_from_n2_beta, euler_rotation,
                            rotate_tensor, voigt_matrix)
from .boundaries3d import AXES
from .definition_fem_envelope3d import BEAM_ENVELOPE
from .fem_mixing3d import (MIXING_ORDERS, MIXING_PROCESSES, SECOND_INPUT, NonlinearMixing3D, channel_names,
                           inexact_terms, mixing_channels)
from .fem_nonlinear3d import (HARMONIC_ORDERS, POLARIZATION_CHUNK_ELEMENTS, HarmonicGeneration3D, NonlinearMedium3D,
                              nonlinear_boundary_issue)

CHI2_MEDIUM = 'chi2_medium'
CHI3_MEDIUM = 'chi3_medium'
HARMONIC_GENERATION = 'harmonic_generation'
NONLINEAR_MIXING = 'nonlinear_mixing'
MEDIUM_ORDERS = {CHI2_MEDIUM: 2, CHI3_MEDIUM: 3}
_SOURCES_COLUMN = 'sources'                  # fem_driven3d.SOURCES_COLUMN (the volume sources' column label)
_VOLUME_SOURCES = ('dipole_source', 'volume_current')
_EXCITATION_FEATURES = ('wave_port', 'lumped_port')
_RULE_POINTS = 45                            # points of the largest tetrahedron rule (degree 8; memory estimate)

_ORIENTATION_PARAMS = (
    Param('orientation', 'choice', 'z_cut', label='Orientation', choices=('z_cut', 'x_cut', 'y_cut', 'euler'),
          choice_labels=(('z_cut', 'Crystal axis c along z'), ('x_cut', 'Crystal axis c along x'),
                         ('y_cut', 'Crystal axis c along y'), ('euler', 'Euler angles')),
          help='Crystal x, y, z along model: z_cut x, y, z; x_cut y, z, x (c along x); y_cut z, x, y (c along y); '
               'euler: Rz(euler_alpha) Rx(euler_beta) Rz(euler_gamma) (column a = crystal axis a in model axes).',
          tip='How the crystal axes lie in the model: the crystal c axis along z, x or y, or Euler angles.'),
    *(Param(f'euler_{angle}', 'float', 0.0, label=f'Euler {angle}', unit='deg',
            visible_if=(('orientation', ('euler',)),), help='z-x-z Euler angle of the rotation crystal -> model axes Rz(alpha) Rx(beta) Rz(gamma).',
            tip='Euler angle of the crystal orientation, in degrees.')
      for angle in ('alpha', 'beta', 'gamma')),
)


def _d_param(name):
    classes = tuple(crystal_class for crystal_class, names in CRYSTAL_CLASSES.items() if name in names)
    return Param(name, 'float', 0.0, label=name, unit='m/V', visible_if=(('crystal_class', classes),),
                 help='d = chi2 / 2 in crystal axes, Voigt il (i polarisation 1 x, 2 y, 3 z; l field pair 1 xx, 2 yy, '
                      '3 zz, 4 yz, 5 xz, 6 xy); SHG with one field component: P(2 omega) = eps0 d E^2.',
                 tip=f'Nonlinear coefficient {name} in metres per volt: 1 pm/V is 1e-12.')


_CHI2_PARAMS = (
    Param('crystal_class', 'choice', '3m', label='Crystal class', choices=CLASS_CHOICES, choice_labels=CLASS_LABELS,
          help='Point group fixing the non-zero d_il as em_fdfd_nonlinear chi2_medium (3m LiNbO3, -43m GaAs, -42m KDP '
               '/ ZnGeP2, -6m2 GaSe with the mirror perpendicular to crystal x, 6mm AlN / GaN, mm2 KTP, 32 quartz, '
               f'general: all 18). {CLASS_FROM_MATERIAL_HELP}',
          tip='Symmetry class of the crystal, which decides which nonlinear coefficients exist.\n\nFrom the material '
              'takes the class and the coefficients of the library material in the selected region, measured at one '
              'wavelength.'),
    *(_d_param(name) for name in CRYSTAL_CLASSES['general']),
    *_ORIENTATION_PARAMS,
    Param('poling', 'float', 1.0, label='Poling', unit='1', field_dependent=True,
          help='Domain sign per element (at its centroid): >= 0 keeps the tensor, < 0 inverts it. Periodic poling: '
               'sign(sin(2 * pi * x / Lambda)), Lambda = 2 pi / |beta(2 omega) - 2 beta(omega)|.',
          tip='Sign of the crystal domain at each point; a formula such as sign(sin(2*pi*x/period)) gives periodic '
              'poling.'),
)

_N2_BETA = (('strength', ('n2_beta',)),)
_CHI3_PARAMS = (
    Param('tensor', 'choice', 'isotropic', label='Tensor', choices=TENSOR_CHOICES, choice_labels=TENSOR_LABELS,
          help='isotropic: chi_xxyy = chi_xyxy = chi_xyyx = chi_xxxx / 3; cubic: those = anisotropy chi_xxxx / 3 in '
               f'crystal axes, rotated by orientation; {TENSOR_GENERAL_HELP}',
          tip='Symmetry of the third-order response: isotropic for glasses, cubic for crystals such as silicon, or a '
              'table of the components of any crystal.'),
    Param('anisotropy', 'float', 1.0, label='Anisotropy', unit='1', min=0.0, visible_if=(('tensor', ('cubic',)),),
          help='rho = 3 chi_xxyy / chi_xxxx of the cubic tensor (silicon ~1.27 at 1.55 um).',
          tip='Cubic anisotropy of the third-order response: 1 is isotropic.'),
    CHI3_RATIOS,
    *(replace(param, visible_if=ORIENTED) if param.name == 'orientation' else param
      for param in _ORIENTATION_PARAMS),
    Param('strength', 'choice', 'n2_beta', label='Strength given by',
          choices=('n2_beta', 'chi3', MATERIAL_CHOICE), choice_labels=STRENGTH_LABELS,
          help='n2_beta: chi_xxxx = (4 eps0 c n0^2 / 3) (n2 - j c tpa_beta / (2 omega_ref)) (n0 = background_index, '
               'omega_ref of reference_wavelength); chi3: chi_xxxx = chi3_real + j chi3_imag. '
               f'{STRENGTH_FROM_MATERIAL_HELP}',
          tip='Whether the strength is given as the Kerr index and two-photon absorption, as chi3 itself, or taken '
              'from the library material in the selected region (measured at one wavelength).'),
    Param('n2', 'float', 0.0, label='Kerr index n2', unit='m^2/W', visible_if=_N2_BETA,
          help='dn = n2 I (silicon ~5e-18, Si3N4 ~2.5e-19, silica ~2.6e-20 m^2/W at 1.55 um).',
          tip='Intensity-dependent refractive index, in square metres per watt.'),
    Param('tpa_beta', 'float', 0.0, label='Two-photon absorption', unit='m/W', min=0.0, visible_if=_N2_BETA,
          help='dI/dz = -beta I^2 (Im chi3 < 0); silicon ~8e-12 m/W at 1.55 um.',
          tip='Two-photon absorption coefficient, in metres per watt.'),
    Param('background_index', 'float', 1.0, label='Background index', unit='1', min=0.0, min_exclusive=True,
          visible_if=_N2_BETA,
          help='n0 of the n2 / beta conversion (one value for the medium).',
          tip='Refractive index used to convert the Kerr index into chi3.'),
    Param('reference_wavelength', 'float', 1.55e-6, label='Reference wavelength', unit='m', min=0.0,
          min_exclusive=True, visible_if=_N2_BETA,
          help='Wavelength of n2 / tpa_beta (omega_ref of the TPA term).',
          tip='Wavelength at which the Kerr index and two-photon absorption are given.'),
    Param('chi3_real', 'float', 0.0, label='chi3 real part', unit='m^2/V^2', visible_if=(('strength', ('chi3',)),),
          help='Re chi_xxxx.', tip='Real part of the third-order susceptibility.'),
    Param('chi3_imag', 'float', 0.0, label='chi3 imaginary part', unit='m^2/V^2', max=0.0,
          visible_if=(('strength', ('chi3',)),),
          help='Im chi_xxxx (< 0 = loss).', tip='Imaginary part of the third-order susceptibility (zero or negative).'),
    Param('thg_scale', 'float', 1.0, label='Third-harmonic factor', unit='1',
          help='Factor on chi3 for THG (the THG chi3 of real materials differs from the Kerr one).',
          tip='Multiplies chi3 for third-harmonic generation; 1 uses the Kerr value.'),
)

_HARMONIC_PARAMS = (
    Param('harmonic', 'int', 2, label='Harmonic', min=2, max=3,
          help='2: second harmonic of the chi2_medium features; 3: third harmonic of the chi3_medium features.',
          tip='Which harmonic of the pump to compute: 2 (second) or 3 (third).'),
    Param('pump', 'str', '', label='Pump column',
          help="Driven column that pumps: '' = column 0 (the volume sources, else the first excitation), 'sources', "
               "a port name (one mode) or 'port:m' (mode m).",
          tip='Which excitation provides the pump; empty uses the first one.'),
    Param('show', 'bool', False, label='Show generated field',
          help='The plotted field becomes the generated harmonic (its wavelength) after every pump wavelength; at most '
               'one harmonic_generation shows.',
          tip='Plot the generated harmonic field instead of the pump field.'),
)

_MEDIUM_TEXT = (
    'Undepleted (fem_nonlinear3d): the pump solve is linear and unchanged; the medium only feeds harmonic_generation, '
    'whose polarisation P(n omega) = eps0 2^(1-n) chi(n) : E..E (SHG eps0 d E^2, THG eps0 chi3 E^3 / 4, the '
    'em_fdfd_nonlinear conventions; chi symmetrised over its source indices) of the pump column is integrated over '
    'the selected elements (PEC elements dropped; quadrature exact up to degree 8). Overlapping media add. No Kerr '
    'self-action (SPM / XPM), no pump depletion, no cascades (chi2 media do not give THG) there; nonlinear_mixing '
    'solves the coupled channels instead (depletion, back-conversion, SFG / DFG, Kerr, TPA).')
_GENERATION_DESCRIPTION = (
    'Undepleted harmonic generation in the driven frequency_domain solve on tetrahedra: after every pump wavelength, '
    'the polarisation of the pump column (chi2_medium for harmonic 2, chi3_medium for 3) drives a second solve at n '
    'omega (materials and dispersion at n omega, the same ports and walls solving their own modes there, no port '
    'excitation; with beam_envelope the envelope wave vector n k, so the mesh must resolve the coherence length pi / '
    "|n beta(omega) - beta(n omega)|). Result 'xy' versus pump wavelength (ascending): generated_power [W] = 1/2 Re "
    'int E(n omega) . J* dV delivered by the polarisation current J = j n omega P, port_power_<port>_<mode> [W] = '
    '|b|^2 leaving each port mode (0 for evanescent modes), harmonic_wavelength [m], pump_power [W] of the pump '
    'column (1 W of a port, the work of the sources else; a warning when generated_power is more than a few percent of '
    'it, which the undepleted pump does not feel); with lossless volumes and walls '
    'generated_power = the sum of the port powers. Pump amplitude: a port excitation carries 1 W incident (so SHG '
    'scales as P_pump^2, THG as P_pump^3 from there). Each pump wavelength costs one more assembly and factorisation.')


_SECOND_VISIBLE = (('process', tuple(process for process, need in SECOND_INPUT.items() if need != 'refused')),)
_PICARD_VISIBLE = (('method', ('picard',)),)
_MIXING_PARAMS = (
    Param('process', 'choice', 'shg', label='Process', choices=MIXING_PROCESSES,
          choice_labels=(('shg', 'Second harmonic (depleted)'), ('thg', 'Third harmonic (depleted)'),
                         ('sfg', 'Sum frequency'), ('dfg', 'Difference frequency'), ('kerr', 'Kerr (SPM / XPM / TPA)')),
          help="Channels: shg pump + sh = '2 pump' (chi2_medium), thg pump + th = '3 pump' (chi3_medium), sfg pump + "
               "second + sum = 'pump + second', dfg pump + second + idler = 'pump - second' (chi2), kerr pump (+ the "
               'second input as an XPM probe; chi3). Every enabled medium enters the mixing table (e.g. chi3 SPM / '
               'XPM beside SHG).',
          tip='Which nonlinear interaction to solve self-consistently.'),
    Param('pump', 'str', '', label='Pump column',
          help="Port excitation of the pump solve that pumps ('' = the first excitation; a port name or 'port:m'); "
               'its 1 W incident is scaled to pump_power. Volume sources cannot pump (no defined power).',
          tip='Which port excitation is the pump; empty uses the first one.'),
    Param('pump_power', 'float', 1.0, label='Pump power', unit='W', min=0.0, min_exclusive=True,
          help='Incident pump power (ignored with a power_sweep).', tip='Incident power of the pump in watts.'),
    Param('power_sweep', 'float_list', None, label='Pump power sweep', unit='W', min=0.0, min_exclusive=True,
          optional=True,
          help='Pump powers in solve order (natural continuation: each warm-started from the previous; list them up '
               'then down to trace a hysteresis loop). The result is then versus pump power; one study wavelength '
               'only.',
          tip='List of pump powers to solve one after the other, for example to trace a bistable loop.'),
    Param('second_pump', 'str', '', label='Second input column', visible_if=_SECOND_VISIBLE,
          help='Port excitation of the second input (sfg / dfg required, kerr optional: an XPM probe), solved at '
               'second_wavelength on twins of the ports.',
          tip='Which port excitation carries the second input wave.'),
    Param('second_wavelength', 'float', 1.0e-6, label='Second input wavelength', unit='m', min=0.0, min_exclusive=True,
          visible_if=_SECOND_VISIBLE,
          help='Vacuum wavelength of the second input (dfg: longer than the pump wavelength).',
          tip='Vacuum wavelength of the second input wave.'),
    Param('second_power', 'float', 1.0, label='Second input power', unit='W', min=0.0, min_exclusive=True,
          visible_if=_SECOND_VISIBLE, help='Incident power of the second input.',
          tip='Incident power of the second input wave in watts.'),
    Param('method', 'choice', 'picard', label='Iteration method', choices=ITERATION_METHODS,
          choice_labels=(('picard', 'Sweeps with Anderson acceleration'), ('newton', "Newton's method")),
          help='picard: block Gauss-Seidel sweeps over the channels (lowest rank first) with Anderson acceleration, '
               'every channel solve a back-substitution on its kept factor; newton: Newton-Krylov with the exact '
               'Jacobian (GMRES in the real inner product, the channel factors as preconditioner, line search): for '
               'strong conversion, cavities and bistable power sweeps.',
          tip='How the coupled channel fields are made consistent.'),
    Param('tolerance', 'float', 1e-8, label='Iteration tolerance', unit='1', min=0.0, min_exclusive=True,
          help='Stop at max_c ||G_c - x_c|| / ||G_c|| <= tolerance (G = the channel fields solved from the stored '
               'fields x); every channel solve is also residual-checked at this level (not below 1e-10).',
          tip='How little the fields may still change between iterations when the solve stops.'),
    Param('max_iterations', 'int', 50, label='Iteration limit', min=1,
          help='Sweeps (picard) or Newton steps per power; not converged: one cold restart (later powers of a '
               'sweep), then an error, or with model_check overridden a warning and the last iterate.',
          tip='Largest number of iterations per pump power.'),
    Param('anderson_depth', 'int', 5, label='Anderson depth', min=0, visible_if=_PICARD_VISIBLE,
          help='picard: history m (0 = relaxed Picard); 2 m complex64 copies of every channel vector.',
          tip='How many previous sweeps the accelerated iteration remembers; 0 switches the acceleration off.'),
    Param('relaxation', 'float', 1.0, label='Relaxation', unit='1', min=0.0, max=1.0, min_exclusive=True,
          visible_if=_PICARD_VISIBLE, help='picard: x + beta f (1 = plain sweeps); 0.3-0.7 for an oscillating '
                                           'iteration.',
          tip='Damping of the sweeps: 1 is undamped; smaller values help when the iteration oscillates.'),
    Param('show', 'str', '', label='Show channel',
          help="Channel whose field becomes the plotted field after every pump wavelength ('' = none: the pump "
               'solve stays shown): pump, second, sh, th, sum or idler (those of the process); at most one '
               'harmonic_generation / nonlinear_mixing shows.',
          tip='Name of the channel to plot, for example sh for the second harmonic; empty keeps the pump.'),
)

_MIXING_DESCRIPTION = (
    'Coupled frequency-domain nonlinear optics on tetrahedra (fem_mixing3d): one Nedelec field per frequency channel, '
    'each solved on its own factor (the pump on the pump solve, the others with twins of the ports at their own '
    'wavelength, materials and dispersion there), the nonlinear polarisation P_c = eps0 sum factor chi : E..E of '
    'the em_fdfd_nonlinear mixing table (2D nlfd conventions; every enabled chi2_medium / chi3_medium enters) in the '
    'right-hand side only, iterated to the fixed point by picard (block Gauss-Seidel + Anderson) or newton '
    '(Newton-Krylov): pump depletion and back-conversion of SHG / THG, SFG / DFG, Kerr SPM / XPM and two-photon '
    "absorption. The pump column (a port excitation) carries pump_power; power_sweep solves the listed powers in "
    "order (natural continuation; up then down traces bistability). Result 'xy' versus pump wavelength (one power) "
    'or versus pump power (sweep): port_power_<channel>_<port>[_<mode>] [W] (|b|^2 leaving each port mode, 0 for '
    'evanescent modes), exchanged_power_<channel> [W] (W_c = omega_c / 2 Im(e^H int W . P), > 0 generated; sum 0 for '
    'a real Kleinman tensor, Manley-Rowe W_c / omega_c), nonlinear_absorbed_power [W] (-sum W_c: TPA), '
    'nonlinear_phase_<input>_<port>[_<mode>] [rad] (phase of b relative to the linear solve: SPM / XPM), sweeps. '
    'With beam_envelope the generated channels use the combined wave vector (terms landing by frequency only are '
    'refused). Mirror faces, Bloch k != 0, the nedelec_krylov solver and reduced sweeps are refused. Each pump '
    'wavelength costs one more assembly and factorisation per further channel (kept in its own slot across the '
    'wavelengths) and a back-substitution per channel and sweep.')


# ---- applies ----
def _element_mask(ctx, solver, feature_spec, selection):
    """Host bool (n_elements,) of the selected objects ('all': every element)."""
    from ...core.backend import to_host
    if selection.is_all:
        return np.ones(solver.domain.n_elements, dtype=bool)
    mask = None
    for name in selection.objects:
        _, object_mask = ctx.object_window_mask(name)   # tetrahedra: (all elements,), element mask
        host = np.asarray(to_host(object_mask), dtype=bool)
        mask = host.copy() if mask is None else mask | host
    if mask is None:
        raise ValueError(f"'{feature_spec.name}' selects no object")
    return mask


def _rotation(values):
    if values['orientation'] == 'euler':
        return euler_rotation(values['euler_alpha'], values['euler_beta'], values['euler_gamma'])
    return CUT_ROTATIONS[values['orientation']]


def chi2_tensor(values):
    """(3, 3, 3) chi(2) [m/V] in model axes of resolved chi2_medium values."""
    crystal_class = values['crystal_class']
    coefficients = {name: float(values[name]) for name in CRYSTAL_CLASSES[crystal_class]}
    return rotate_tensor(chi2_from_voigt(voigt_matrix(crystal_class, coefficients)), _rotation(values))


def chi3_tensor(values):
    """(3, 3, 3, 3) chi(3) [m^2/V^2] in model axes of resolved chi3_medium values (the Kerr / TPA tensor: thg_scale is
    the medium's 'THG' process scale, _apply_chi3_medium)."""
    if values['strength'] == 'chi3':
        chi_xxxx = complex(values['chi3_real'], values['chi3_imag'])
    else:
        chi_xxxx = chi3_from_n2_beta(values['n2'], values['tpa_beta'], values['background_index'],
                                     2.0 * math.pi * C0 / values['reference_wavelength'])
    tensor = chi3_in_crystal_axes(values, chi_xxxx)
    return tensor if values['tensor'] == 'isotropic' else rotate_tensor(tensor, _rotation(values))


def chi3_process_scales(values):
    """((process, factor), ...) of a chi3_medium: thg_scale on the third-harmonic / triple-sum interactions (THG,
    TFG, as the 2D nlfd chi3_medium); the Kerr (SPM / XPM / TPA) and FWM terms keep chi3."""
    return (('THG', float(values['thg_scale'])), ('TFG', float(values['thg_scale'])))


def _apply_chi2_medium(ctx, solver, feature_spec, values, selection):
    from ...core.backend import to_host
    if values['crystal_class'] == MATERIAL_CHOICE:
        check_library_data(ctx, feature_spec.selection, 2, c_axis=_rotation(values)[:, 2])
        values = with_library_chi2(ctx.spec, feature_spec.selection, values)
    mask = _element_mask(ctx, solver, feature_spec, selection)
    poling = ctx.eval_field(values['poling'], mask=None)
    if hasattr(poling, 'shape'):   # per element (tetrahedra: element centroids)
        factor = np.where(np.asarray(to_host(poling), dtype=np.float64).reshape(-1) < 0.0, -1.0, 1.0)
    else:
        factor = None if poling >= 0.0 else -1.0
    return solver.add_nonlinear_medium(NonlinearMedium3D(feature_spec.name, 2, chi2_tensor(values), mask, factor))


def _apply_chi3_medium(ctx, solver, feature_spec, values, selection):
    values = with_library_chi3(ctx.spec, feature_spec.selection, values)   # validation checked the wavelengths
    mask = _element_mask(ctx, solver, feature_spec, selection)
    return solver.add_nonlinear_medium(NonlinearMedium3D(feature_spec.name, 3, chi3_tensor(values), mask,
                                                         process_scales=chi3_process_scales(values)))


def _apply_nonlinear_mixing(ctx, solver, feature_spec, values, selection):
    process = values['process']
    second = (values['second_pump'] or None) if SECOND_INPUT[process] != 'refused' else None
    return solver.add_nonlinear_mixing(NonlinearMixing3D(
        feature_spec.name, process, pump=values['pump'] or None, pump_power=values['pump_power'],
        second_pump=second, second_wavelength=values['second_wavelength'] if second else None,
        second_power=values['second_power'], power_sweep=tuple(values['power_sweep'] or ()), method=values['method'],
        tolerance=values['tolerance'], max_iterations=int(values['max_iterations']),
        anderson_depth=int(values['anderson_depth']), relaxation=values['relaxation'], show=values['show'] or None))


def _apply_harmonic_generation(ctx, solver, feature_spec, values, selection):
    return solver.add_harmonic_generation(HarmonicGeneration3D(feature_spec.name, int(values['harmonic']),
                                                               pump=values['pump'] or None, show=values['show']))


# ---- result ----
def harmonic_generation_result(generation, solver) -> dict:
    """'xy' generated and per-port-mode powers versus pump wavelength (_GENERATION_DESCRIPTION)."""
    omegas = sorted(generation.records, reverse=True)   # ascending wavelength
    if not omegas:
        raise ValueError(f"harmonic generation '{generation.label}': not solved yet (run the frequency_domain study)")
    records = [generation.records[omega] for omega in omegas]
    series = {'generated_power': np.array([record['generated_power'] for record in records])}
    units = {'generated_power': 'W'}
    for label, powers in records[0]['port_powers'].items():
        for mode in range(len(powers)):
            name = f'port_power_{label}' if len(powers) == 1 else f'port_power_{label}_{mode + 1}'
            series[name] = np.array([float(record['port_powers'][label][mode]) for record in records])
            units[name] = 'W'
    series['harmonic_wavelength'] = np.array([record['wavelength'] for record in records])
    units['harmonic_wavelength'] = 'm'
    pump = series['pump_power'] = np.array([record['pump_power'] for record in records])
    units['pump_power'] = 'W'
    wavelength = 2.0 * math.pi * C0 / np.array(omegas)
    result = {'kind': 'xy', 'x': wavelength, 'x_label': 'Pump wavelength', 'x_unit': 'm', 'y_label': 'Generated power',
              'series': series, 'series_units': units, 'frequency': C0 / wavelength, 'wavelength': wavelength.copy()}
    share = np.divide(series['generated_power'], pump, out=np.zeros(pump.size), where=pump > 0.0)   # False for NaN
    worst = int(np.argmax(share))   # lossless chi: the pump would lose what the harmonic gains
    text = depletion_text(share[worst], series['generated_power'][worst], pump[worst], 'W',
                          f"the pump column {records[worst]['pump_column']}", setting='harmonic_generation',
                          cure='nonlinear_mixing (same media)')
    if text:
        result['warnings'] = [f'{wavelength_label(wavelength[worst])}: {text}']
    return result


def nonlinear_mixing_result(mixing, solver) -> dict:
    """'xy' port, exchanged and absorbed powers, nonlinear phases and sweeps versus pump wavelength (one power) or
    versus pump power (power_sweep, one wavelength) (_MIXING_DESCRIPTION)."""
    omegas = sorted(mixing.records, reverse=True)   # ascending wavelength
    if not omegas:
        raise ValueError(f"nonlinear mixing '{mixing.label}': not solved yet (run the frequency_domain study)")
    if mixing.swept:
        if len(omegas) > 1:
            raise ValueError(f"nonlinear mixing '{mixing.label}': a power_sweep is plotted versus power at one pump "
                             f'wavelength, but {len(omegas)} were solved')
        points = mixing.records[omegas[0]]['points']
        wavelength = np.full(len(points), 2.0 * math.pi * C0 / omegas[0])
        x, x_label, x_unit = np.array([point['power'] for point in points]), 'Pump power', 'W'
    else:
        points = [mixing.records[omega]['points'][0] for omega in omegas]
        wavelength = 2.0 * math.pi * C0 / np.array(omegas)
        x, x_label, x_unit = wavelength.copy(), 'Pump wavelength', 'm'
    series, units = {}, {}

    def add(name, values, unit):
        series[name] = np.array(values, dtype=np.float64)
        units[name] = unit

    first = points[0]
    for key, prefix, unit in (('port_powers', 'port_power', 'W'), ('nonlinear_phase', 'nonlinear_phase', 'rad')):
        for channel, ports in first[key].items():
            for label, values in ports.items():
                for mode in range(len(values)):
                    suffix = '' if len(values) == 1 else f'_{mode + 1}'
                    add(f'{prefix}_{channel}_{label}{suffix}', [point[key][channel][label][mode] for point in points],
                        unit)
    for channel in first['exchanged_power']:
        add(f'exchanged_power_{channel}', [point['exchanged_power'][channel] for point in points], 'W')
    add('nonlinear_absorbed_power', [point['nonlinear_absorbed_power'] for point in points], 'W')
    add('sweeps', [point['sweeps'] for point in points], '1')
    return {'kind': 'xy', 'x': x, 'x_label': x_label, 'x_unit': x_unit, 'y_label': 'Power', 'series': series,
            'series_units': units, 'frequency': C0 / wavelength, 'wavelength': wavelength}


# ---- validation ----
def _study_issues(vctx, path, feature_type):
    study = vctx.spec.study.type
    if study == FREQUENCY_DOMAIN_STUDY:
        return []
    return [Issue('warning', path, f'{feature_type} acts only in a {FREQUENCY_DOMAIN_STUDY} study; the {study} study '
                                   'ignores it')]


def _enabled(physics_spec, *types):
    return [feature for feature in physics_spec.features if feature.enabled and feature.type in types]


def _values_of(vctx, physics_spec, feature):
    try:
        feature_type = vctx.registry.physics_type(physics_spec.type).feature_type(feature.type)
        return resolve_values(feature_type.params, feature.params if isinstance(feature.params, dict) else {},
                              vctx.parameters)
    except (ValueError, KeyError, TypeError):
        return None


def _pump_wavelengths(vctx, physics_spec) -> list:
    """Pump wavelengths [m] of the study and the second input wavelengths of nonlinear_mixing (inputs of the media)."""
    from ..em.definition_common import all_solved_wavelengths
    settings = _physics_settings(vctx, physics_spec)
    wavelengths = [] if settings is None else list(all_solved_wavelengths(
        vctx.spec, physics_spec, settings, vctx.parameters, vctx.registry) or ())
    for feature in _enabled(physics_spec, NONLINEAR_MIXING):
        values = _values_of(vctx, physics_spec, feature)
        if values is not None and values['second_pump'] and SECOND_INPUT[values['process']] != 'refused':
            wavelengths.append(values['second_wavelength'])
    return wavelengths


def _validate_medium(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = _study_issues(vctx, path, feature_spec.type)
    order = MEDIUM_ORDERS[feature_spec.type]
    values, library = validated_library_values(
        vctx.spec, path, feature_spec.selection, values, order, _pump_wavelengths(vctx, physics_spec),
        c_axis=_rotation(values)[:, 2] if order == 2 else None,
        replaced={} if order == 2 else {'background_index': 1.0, 'reference_wavelength': 1.55e-6})
    issues += library
    if values is None:
        return issues
    try:
        tensor = chi2_tensor(values) if order == 2 else chi3_tensor(values)
    except ValueError as exc:
        return issues + [Issue('error', path, str(exc))]
    strengths = CRYSTAL_CLASSES[values['crystal_class']] if order == 2 else ('n2', 'tpa_beta', 'chi3_real', 'chi3_imag')
    if not np.abs(tensor).max() > 0.0 and stays_idle(vctx, feature_spec.params, strengths):
        issues.append(Issue('warning', path, f'chi{order} is 0: the medium generates nothing'))
    generations = [_values_of(vctx, physics_spec, feature)
                   for feature in _enabled(physics_spec, HARMONIC_GENERATION)]
    mixings = [_values_of(vctx, physics_spec, feature) for feature in _enabled(physics_spec, NONLINEAR_MIXING)]
    if (not any(generation is not None and int(generation['harmonic']) == order for generation in generations)
            and not any(mixing is not None for mixing in mixings)):
        issues.append(Issue('warning', path, f'no harmonic_generation with harmonic {order} and no nonlinear_mixing: '
                                             'the medium is unused (the pump solve itself is linear)'))
    return issues


def _physics_settings(vctx, physics_spec):
    """Resolved settings of the physics, or None when they do not resolve (reported by the physics validate)."""
    try:
        return resolve_values(vctx.registry.physics_type(physics_spec.type).settings, physics_spec.settings or {},
                              vctx.parameters)
    except (ValueError, KeyError, TypeError):
        return None


def _boundary_issues(vctx, physics_spec, path) -> list:
    """The mirror / Bloch refusal of the nonlinear solves (fem_nonlinear3d.nonlinear_boundary_issue) as an error."""
    settings = _physics_settings(vctx, physics_spec)
    if settings is None:
        return []
    faces = {face: settings[f'bc_{face}'] for face in FACES_3D}
    bloch = {axis: settings[f'bloch_k{axis}'] for axis in AXES if settings[f'bc_{axis}_lo'] == 'periodic'}
    issue = nonlinear_boundary_issue(faces, bloch)
    return [] if issue is None else [Issue('error', path, issue)]


def _excitation_labels(vctx, physics_spec) -> list:
    """Column labels of the driven solve (fem_driven3d order): 'sources', then each port's excitation labels."""
    labels = [_SOURCES_COLUMN] if _enabled(physics_spec, *_VOLUME_SOURCES) else []
    for feature in _enabled(physics_spec, *_EXCITATION_FEATURES):
        values = _values_of(vctx, physics_spec, feature)
        modes = 1 if values is None or feature.type != 'wave_port' else int(values['n_modes'])
        labels += [feature.name] if modes == 1 else [f'{feature.name}:{mode + 1}' for mode in range(modes)]
    return labels


def _validate_harmonic_generation(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = _study_issues(vctx, path, HARMONIC_GENERATION) + _boundary_issues(vctx, physics_spec, path)
    harmonic = int(values['harmonic'])
    if harmonic not in HARMONIC_ORDERS:
        return issues + [Issue('error', path, f'harmonic must be 2 or 3, got {harmonic}')]
    medium = CHI2_MEDIUM if harmonic == 2 else CHI3_MEDIUM
    if not _enabled(physics_spec, medium):
        issues.append(Issue('error', path, f'harmonic {harmonic} needs an enabled {medium} feature'))
    labels = _excitation_labels(vctx, physics_spec)
    if values['pump'] and values['pump'] not in labels:
        issues.append(Issue('error', path, f"pump column '{values['pump']}' is not one of the driven columns "
                                           f"({', '.join(labels) or 'none'})"))
    issues += _showing_issues(vctx, physics_spec, path)
    return issues


def _showing_issues(vctx, physics_spec, path) -> list:
    """Error when more than one harmonic_generation / nonlinear_mixing shows its field."""
    showing = [feature.name for feature in _enabled(physics_spec, HARMONIC_GENERATION, NONLINEAR_MIXING)
               if (_values_of(vctx, physics_spec, feature) or {}).get('show')]
    if len(showing) > 1:
        return [Issue('error', path, f'at most one harmonic_generation / nonlinear_mixing may show its field, got '
                                     f'{showing}')]
    return []


def _media_tensors(vctx, physics_spec):
    """nlfd MediumTensor of every enabled chi2_medium / chi3_medium (tensor and process scales), None when one does
    not resolve (reported by its own validate)."""
    media = []
    for feature in _enabled(physics_spec, CHI2_MEDIUM, CHI3_MEDIUM):
        values = _values_of(vctx, physics_spec, feature)
        if values is None:
            return None
        try:
            if feature.type == CHI2_MEDIUM:
                values = with_library_chi2(vctx.spec, feature.selection, values)
                media.append(MediumTensor.from_tensor(feature.name, 2, chi2_tensor(values)))
            else:
                values = with_library_chi3(vctx.spec, feature.selection, values)
                media.append(MediumTensor.from_tensor(feature.name, 3, chi3_tensor(values),
                                                      chi3_process_scales(values)))
        except ValueError:
            return None
    return media


def _mixing_table_issues(vctx, physics_spec, path, values, wavelengths, second) -> list:
    """Errors of the mixing tables at every solved pump wavelength (channel frequencies, no coupling term, a channel
    nothing generates, inexact terms under the envelope), else the first wavelength's table as info lines."""
    media = _media_tensors(vctx, physics_spec)
    if media is None or not wavelengths:
        return []
    process = values['process']
    enveloped = bool(_enabled(physics_spec, BEAM_ENVELOPE))
    lines = None
    for wavelength in wavelengths:
        where = f'pump wavelength {wavelength * 1e9:.6g} nm'
        try:
            channels, inputs = mixing_channels(process, wavelength, values['second_wavelength'] if second else None)
        except ValueError as exc:
            return [Issue('error', path, f'{where}: {exc}')]
        table = build_mixing_table(channels, media)
        if not table.terms:
            return [Issue('error', path, f'{where}: no mixing term of the enabled media couples the channels '
                                         f"{', '.join(channel.name for channel in channels)} (zero tensor components "
                                         'for this process)')]
        targets = {term.target for term in table.terms}
        missing = [channel.name for index, channel in enumerate(channels)
                   if channel.name not in inputs and index not in targets]
        if missing:
            return [Issue('error', path, f'{where}: no mixing term generates {missing}')]
        if enveloped and inexact_terms(table):
            return [Issue('error', path, f'{where}: under the beam envelope the terms {inexact_terms(table)} land on '
                                         'their channel by frequency only (another wave vector): not built')]
        if lines is None:
            lines = describe_mixing(table)
    return [Issue('info', path, f'mixing term: {line}') for line in lines or ()]


def _validate_nonlinear_mixing(vctx, physics_spec, feature_spec, values):
    from .definition_fdfd3d import KRYLOV_TYPE   # definition_fdfd3d imports this module
    from ..em.definition_common import all_solved_wavelengths
    path = feature_path(physics_spec, feature_spec)
    issues = _study_issues(vctx, path, NONLINEAR_MIXING) + _boundary_issues(vctx, physics_spec, path)
    process = values['process']
    order = MIXING_ORDERS[process]
    medium = CHI2_MEDIUM if order == 2 else CHI3_MEDIUM
    if not _enabled(physics_spec, medium):
        issues.append(Issue('error', path, f'process {process} needs an enabled {medium} feature'))
    labels = [label for label in _excitation_labels(vctx, physics_spec) if label != _SOURCES_COLUMN]
    second = (values['second_pump'] or None) if SECOND_INPUT[process] != 'refused' else None
    if not labels:
        issues.append(Issue('error', path, 'the pump must be a port excitation (wave_port or lumped_port): a volume '
                                           'source carries no defined input power'))
    for name, label in (('pump', values['pump'] or None), ('second_pump', second)):
        if label is not None and labels and label not in labels:
            issues.append(Issue('error', path, f"{name} '{label}' is not one of the port excitation columns "
                                               f"({', '.join(labels)})"))
    if SECOND_INPUT[process] == 'required' and second is None:
        issues.append(Issue('error', path, f'process {process} needs a second input: set second_pump'))
    linear = (vctx.solvers(physics_spec) or {}).get('linear')
    if linear is not None and linear.solver_type.name == KRYLOV_TYPE:
        issues.append(Issue('error', path, 'nonlinear mixing needs a sparse_direct linear solver: every iteration '
                                           'back-substitutes on the channel factors'))
    study_settings = vctx.spec.study.settings if isinstance(vctx.spec.study.settings, dict) else {}
    if vctx.spec.study.type == FREQUENCY_DOMAIN_STUDY and study_settings.get('sweep_method') == 'reduced':
        issues.append(Issue('error', path, "the reduced wavelength sweep gives no pump factor to iterate on: use "
                                           "sweep_method 'direct'"))
    names = channel_names(process, second is not None)
    if values['show'] and values['show'] not in names:
        issues.append(Issue('error', path, f"show '{values['show']}' is not a channel of {process} "
                                           f"({', '.join(names)})"))
    issues += _showing_issues(vctx, physics_spec, path)
    settings = _physics_settings(vctx, physics_spec)
    wavelengths = None if settings is None else all_solved_wavelengths(vctx.spec, physics_spec, settings,
                                                                       vctx.parameters, vctx.registry)
    if values['power_sweep']:
        if wavelengths is not None and len(wavelengths) > 1:
            issues.append(Issue('error', path, f'a power_sweep runs at one pump wavelength; the study solves '
                                               f'{len(wavelengths)}'))
        if values['method'] == 'picard':
            issues.append(Issue('warning', path, 'picard on a power sweep: near a bistable fold the sweeps diverge '
                                                 "(an error after one cold restart); method 'newton' follows a "
                                                 'branch further'))
    return issues + _mixing_table_issues(vctx, physics_spec, path, values, wavelengths, second)


# ---- memory ----
def _medium_memory(values, n_selected_cells, mesh):
    """Host: the per-element mask and factor (the quadrature chunks are bounded: fem_nonlinear3d)."""
    if mesh is None or mesh.kind != TETRAHEDRON_MESH:
        return MemoryEstimate.from_items(())
    return MemoryEstimate.from_items((), host_items=(
        ('nonlinear medium element mask and factor (bool + float64 per element)', 9 * int(mesh.n_elements)),
        ('polarisation quadrature chunk (4,096 elements: points x 3^n complex128)',
         POLARIZATION_CHUNK_ELEMENTS * _RULE_POINTS * 27 * COMPLEX128_BYTES)))


def _generation_memory(values, n_selected_cells, mesh):
    """Host: the harmonic solve's moments, load, free right-hand side and solutions (degree 2: an upper figure); its
    factor replaces the pump's kept factor (same size class), its port twins as the wave port estimates."""
    if mesh is None or mesh.kind != TETRAHEDRON_MESH:
        return MemoryEstimate.from_items(())
    unknowns = 2 * int(mesh.n_edges + mesh.n_faces)
    return MemoryEstimate.from_items((), host_items=(
        ('harmonic solve vectors (moments, load, free rhs and solutions: complex128)',
         5 * unknowns * COMPLEX128_BYTES),))


def _mixing_memory(values, n_selected_cells, mesh, context):
    """Host: (channels - 1) further factors of the driven operator's size (each kept in its own slot; cuDSS:
    external), the coefficient store, the channel solutions, loads and right-hand sides, picard's Anderson history
    (2 x depth complex64 store vectors) or newton's GMRES basis (GMRES_RESTART + 1 complex64) and NEWTON_BUFFERS
    complex128 store vectors, and the quadrature chunk (one medium's slot fields and products)."""
    if mesh is None or mesh.kind != TETRAHEDRON_MESH:
        return MemoryEstimate.from_items(())
    from ...solvers.direct_estimates import mesh_factor_entries
    from ...model.definition_helpers import element_order, linear_host_direct_at, linear_solver_cudss
    from ..em.memory_estimates import cudss_factor_items, host_factor_items
    from .definition_fdfd3d import _NEDELEC_ROW_ENTRIES, nedelec_unknowns
    physics_spec = context.physics_spec
    try:
        settings = resolve_values(context.registry.physics_type(physics_spec.type).settings,
                                  physics_spec.settings or {}, context.parameters)
    except (ValueError, KeyError, TypeError):
        return MemoryEstimate.from_items(())
    second = SECOND_INPUT[values['process']] != 'refused' and bool(values['second_pump'])
    extra = len(channel_names(values['process'], second)) - 1
    channels = extra + 1
    order = element_order(settings)
    unknowns = nedelec_unknowns(mesh, settings)
    entries = _NEDELEC_ROW_ENTRIES[order] * unknowns
    counted = mesh_factor_entries(mesh, order, unknowns, element='nedelec')
    host_items, external_items, external_extra = [], [], 0
    for index in range(extra):
        label = f'nonlinear mixing channel {index + 2}'
        if linear_solver_cudss(context.solvers):
            items, more = cudss_factor_items(f'the {label} operator', unknowns, entries, dimensions=3, general=True,
                                             role='linear')
            external_items += items
            external_extra = max(external_extra, more)
            continue
        host_items += host_factor_items(linear_host_direct_at(context, unknowns) or 'superlu',
                                        f'SuperLU L + U factors of the {label} operator', counted, unknowns, entries,
                                        symmetric=False, role='linear')
        host_items.append((f'{label}: operator, row scale and border (complex128)',
                           _NEDELEC_ROW_ENTRIES[order] * (COMPLEX128_BYTES + 4) * unknowns))
    vector = COMPLEX128_BYTES * unknowns
    host_items.append(('nonlinear mixing store, solutions, loads, right-hand sides and moments (complex128)',
                       6 * channels * vector))
    if values['method'] == 'newton':
        host_items.append(('Newton-Krylov GMRES basis (complex64) and Newton vectors (complex128)',
                           channels * vector * ((GMRES_RESTART + 1) // 2 + NEWTON_BUFFERS)))
    else:
        host_items.append(('Anderson history (2 x depth complex64 store vectors)',
                           channels * vector * int(values['anderson_depth'])))
    host_items.append(('mixing quadrature chunk (4,096 elements: slot fields, products 3^n, complex128)',
                       POLARIZATION_CHUNK_ELEMENTS * _RULE_POINTS * (27 * 3 + 3 * channels) * COMPLEX128_BYTES))
    return MemoryEstimate.from_items((), host_items=tuple(host_items), external_items=tuple(external_items),
                                     external_extra=external_extra)


def mixing_time_counts(context) -> tuple:
    """(further factorisations, guessed channel solves, their limit) per study wavelength of the enabled
    nonlinear_mixing features: picard min(PICARD_SWEEPS_GUESS, max_iterations) sweeps x channels per power, newton
    NEWTON_STEPS_GUESS steps of NEWTON_EVALUATIONS_PER_STEP_GUESS evaluations and NEWTON_PRODUCTS_PER_STEP_GUESS
    Jacobian products (each a solve per channel) per power (the nlfd guesses), + one linear solve per second input."""
    from ..nlfd.definition import (NEWTON_EVALUATIONS_PER_STEP_GUESS, NEWTON_PRODUCTS_PER_STEP_GUESS,
                                   NEWTON_STEPS_GUESS, PICARD_SWEEPS_GUESS)
    from ..nlfd.iteration import GMRES_MAX_ITERATIONS
    physics_type = context.registry.physics_type(context.physics_spec.type)
    factorizations = solves = limit = 0.0
    for feature in context.physics_spec.features:
        if not feature.enabled or feature.type != NONLINEAR_MIXING:
            continue
        try:
            values = resolve_values(physics_type.feature_type(NONLINEAR_MIXING).params,
                                    feature.params if isinstance(feature.params, dict) else {}, context.parameters)
        except (ValueError, KeyError, TypeError):   # reported by its validate
            continue
        second = SECOND_INPUT[values['process']] != 'refused' and bool(values['second_pump'])
        channels = float(len(channel_names(values['process'], second)))
        powers = float(len(values['power_sweep'] or ()) or 1)
        iterations = int(values['max_iterations'])
        factorizations += channels - 1.0
        solves += float(second)
        if values['method'] == 'newton':
            steps = min(NEWTON_STEPS_GUESS, iterations)
            solves += powers * channels * (1.0 + steps * (NEWTON_EVALUATIONS_PER_STEP_GUESS
                                                          + NEWTON_PRODUCTS_PER_STEP_GUESS))
            limit += powers * channels * 2.0 * (1.0 + iterations * (_ARMIJO_EVALUATIONS + GMRES_MAX_ITERATIONS))
        else:
            solves += powers * channels * min(PICARD_SWEEPS_GUESS, iterations)
            limit += powers * channels * 2.0 * iterations   # one cold restart per power at most
    return factorizations, solves, limit


_ARMIJO_EVALUATIONS = 9   # nlfd.iteration: at most 1 + _MAX_BACKTRACKS evaluations per Newton step


_GRIDS = (TETRAHEDRON_MESH,)
NONLINEAR_FEATURES = (
    FeatureType(CHI2_MEDIUM, 'Second-order nonlinear medium', 'domain_condition', 'domain', params=_CHI2_PARAMS,
                description='Bulk chi2 of the selected objects (crystal-class tensor rotated into model axes, times '
                            'the poling sign per element) for second-harmonic generation. ' + _MEDIUM_TEXT,
                summary='Gives the selected objects a second-order optical nonlinearity for second-harmonic '
                        'generation, with crystal class, cut and optional periodic poling.',
                apply=_apply_chi2_medium, validate=_validate_medium, memory_estimate=_medium_memory, grids=_GRIDS),
    FeatureType(CHI3_MEDIUM, 'Third-order nonlinear medium', 'domain_condition', 'domain', params=_CHI3_PARAMS,
                description='Bulk chi3 of the selected objects (isotropic or cubic) for third-harmonic generation '
                            '(times thg_scale, which scales the THG terms only: the Kerr / TPA terms of '
                            'nonlinear_mixing keep chi3). ' + _MEDIUM_TEXT,
                summary='Gives the selected objects a third-order optical nonlinearity for third-harmonic generation.',
                apply=_apply_chi3_medium, validate=_validate_medium, memory_estimate=_medium_memory, grids=_GRIDS),
    FeatureType(HARMONIC_GENERATION, 'Harmonic generation', 'monitor', None, params=_HARMONIC_PARAMS,
                result_kind='xy', description=_GENERATION_DESCRIPTION,
                summary='Computes the second or third harmonic the nonlinear media generate from the pump at every '
                        'wavelength, and the power leaving through each port.',
                apply=_apply_harmonic_generation, result=object_result(harmonic_generation_result, with_solver=True),
                validate=_validate_harmonic_generation, memory_estimate=_generation_memory, grids=_GRIDS),
    FeatureType(NONLINEAR_MIXING, 'Nonlinear mixing', 'monitor', None, params=_MIXING_PARAMS, result_kind='xy',
                description=_MIXING_DESCRIPTION,
                summary='Solves the coupled nonlinear waves self-consistently: pump depletion in harmonic generation, '
                        'sum and difference frequencies, Kerr self- and cross-phase modulation and two-photon '
                        'absorption, also over a sweep of pump powers.',
                apply=_apply_nonlinear_mixing, result=object_result(nonlinear_mixing_result, with_solver=True),
                validate=_validate_nonlinear_mixing, memory_estimate=_mixing_memory, memory_estimate_context=True,
                grids=_GRIDS),
)
