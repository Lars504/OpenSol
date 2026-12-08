"""Model features of em_fdfd_3d on tetrahedra for undepleted harmonic generation (frequency_domain, fem_nonlinear3d):
'chi2_medium' / 'chi3_medium' (bulk chi(2) / chi(3) of the selected objects, the 2D nlfd tensor conventions and
crystal classes) and 'harmonic_generation' (after every pump wavelength the polarisation of a pump column is solved
at 2 omega / 3 omega with the same ports: generated and per-port powers); params, applies, results, validation and
memory estimates; definition_fdfd3d appends NONLINEAR_FEATURES."""
import math
from dataclasses import replace

import numpy as np

from ...core.constants import C0, FACES_3D, TETRAHEDRON_MESH
from ...core.memory_estimate import COMPLEX128_BYTES, MemoryEstimate
from ...model.schema import FREQUENCY_DOMAIN_STUDY, FeatureType, Issue, Param, feature_path, resolve_values
from ..em.definition_common import object_result
from ..nlfd.tensors import (CRYSTAL_CLASSES, CUT_ROTATIONS, chi2_from_voigt, chi3_cubic, chi3_from_n2_beta,
                            chi3_isotropic, euler_rotation, rotate_tensor, voigt_matrix)
from .boundaries3d import AXES
from .fem_nonlinear3d import (HARMONIC_ORDERS, POLARIZATION_CHUNK_ELEMENTS, HarmonicGeneration3D, NonlinearMedium3D,
                              nonlinear_boundary_issue)

CHI2_MEDIUM = 'chi2_medium'
CHI3_MEDIUM = 'chi3_medium'
HARMONIC_GENERATION = 'harmonic_generation'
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
    Param('crystal_class', 'choice', '3m', label='Crystal class', choices=tuple(CRYSTAL_CLASSES),
          help='Point group fixing the non-zero d_il as em_fdfd_nonlinear chi2_medium (3m LiNbO3, -43m GaAs, 6mm '
               'AlN / GaN, mm2 KTP, 32 quartz, general: all 18).',
          tip='Symmetry class of the crystal, which decides which nonlinear coefficients exist.'),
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
    Param('tensor', 'choice', 'isotropic', label='Tensor', choices=('isotropic', 'cubic'),
          help='isotropic: chi_xxyy = chi_xyxy = chi_xyyx = chi_xxxx / 3; cubic: those = anisotropy chi_xxxx / 3 in '
               'crystal axes, rotated by orientation.',
          tip='Symmetry of the third-order response: isotropic for glasses, cubic for crystals such as silicon.'),
    Param('anisotropy', 'float', 1.0, label='Anisotropy', unit='1', min=0.0, visible_if=(('tensor', ('cubic',)),),
          help='rho = 3 chi_xxyy / chi_xxxx of the cubic tensor (silicon ~1.27 at 1.55 um).',
          tip='Cubic anisotropy of the third-order response: 1 is isotropic.'),
    *(replace(param, visible_if=(('tensor', ('cubic',)),)) if param.name == 'orientation' else param
      for param in _ORIENTATION_PARAMS),
    Param('strength', 'choice', 'n2_beta', label='Strength given by', choices=('n2_beta', 'chi3'),
          help='n2_beta: chi_xxxx = (4 eps0 c n0^2 / 3) (n2 - j c tpa_beta / (2 omega_ref)) (n0 = background_index, '
               'omega_ref of reference_wavelength); chi3: chi_xxxx = chi3_real + j chi3_imag.',
          tip='Whether the strength is given as the Kerr index and two-photon absorption, or as chi3 itself.'),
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
    'self-action (SPM / XPM), no pump depletion, no cascades (chi2 media do not give THG).')
_GENERATION_DESCRIPTION = (
    'Undepleted harmonic generation in the driven frequency_domain solve on tetrahedra: after every pump wavelength, '
    'the polarisation of the pump column (chi2_medium for harmonic 2, chi3_medium for 3) drives a second solve at n '
    'omega (materials and dispersion at n omega, the same ports and walls solving their own modes there, no port '
    'excitation; with beam_envelope the envelope wave vector n k, so the mesh must resolve the coherence length pi / '
    "|n beta(omega) - beta(n omega)|). Result 'xy' versus pump wavelength (ascending): generated_power [W] = 1/2 Re "
    'int E(n omega) . J* dV delivered by the polarisation current J = j n omega P, port_power_<port>_<mode> [W] = '
    '|b|^2 leaving each port mode (0 for evanescent modes), harmonic_wavelength [m]; with lossless volumes and walls '
    'generated_power = the sum of the port powers. Pump amplitude: a port excitation carries 1 W incident (so SHG '
    'scales as P_pump^2, THG as P_pump^3 from there). Each pump wavelength costs one more assembly and factorisation.')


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
    if values['tensor'] == 'isotropic':
        return chi3_isotropic(chi_xxxx)
    return rotate_tensor(chi3_cubic(chi_xxxx, values['anisotropy']), _rotation(values))


def chi3_process_scales(values):
    """((process, factor), ...) of a chi3_medium: thg_scale on the third-harmonic / triple-sum interactions (THG,
    TFG, as the 2D nlfd chi3_medium); the Kerr (SPM / XPM / TPA) and FWM terms keep chi3."""
    return (('THG', float(values['thg_scale'])), ('TFG', float(values['thg_scale'])))


def _apply_chi2_medium(ctx, solver, feature_spec, values, selection):
    from ...core.backend import to_host
    mask = _element_mask(ctx, solver, feature_spec, selection)
    poling = ctx.eval_field(values['poling'], mask=None)
    if hasattr(poling, 'shape'):   # per element (tetrahedra: element centroids)
        factor = np.where(np.asarray(to_host(poling), dtype=np.float64).reshape(-1) < 0.0, -1.0, 1.0)
    else:
        factor = None if poling >= 0.0 else -1.0
    return solver.add_nonlinear_medium(NonlinearMedium3D(feature_spec.name, 2, chi2_tensor(values), mask, factor))


def _apply_chi3_medium(ctx, solver, feature_spec, values, selection):
    mask = _element_mask(ctx, solver, feature_spec, selection)
    return solver.add_nonlinear_medium(NonlinearMedium3D(feature_spec.name, 3, chi3_tensor(values), mask,
                                                         process_scales=chi3_process_scales(values)))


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
    wavelength = 2.0 * math.pi * C0 / np.array(omegas)
    return {'kind': 'xy', 'x': wavelength, 'x_label': 'Pump wavelength', 'x_unit': 'm', 'y_label': 'Generated power',
            'series': series, 'series_units': units, 'frequency': C0 / wavelength, 'wavelength': wavelength.copy()}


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


def _validate_medium(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = _study_issues(vctx, path, feature_spec.type)
    order = MEDIUM_ORDERS[feature_spec.type]
    try:
        tensor = chi2_tensor(values) if order == 2 else chi3_tensor(values)
    except ValueError as exc:
        return issues + [Issue('error', path, str(exc))]
    if not np.abs(tensor).max() > 0.0:
        issues.append(Issue('warning', path, f'chi{order} is 0: the medium generates nothing'))
    generations = [_values_of(vctx, physics_spec, feature)
                   for feature in _enabled(physics_spec, HARMONIC_GENERATION)]
    if not any(generation is not None and int(generation['harmonic']) == order for generation in generations):
        issues.append(Issue('warning', path, f'no harmonic_generation with harmonic {order}: the medium is unused '
                                             '(the pump solve itself is linear)'))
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
    showing = [feature.name for feature in _enabled(physics_spec, HARMONIC_GENERATION)
               if (_values_of(vctx, physics_spec, feature) or {}).get('show')]
    if len(showing) > 1:
        issues.append(Issue('error', path, f"at most one harmonic_generation may show its field, got {showing}"))
    return issues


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
)
