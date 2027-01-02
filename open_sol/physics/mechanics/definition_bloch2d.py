"""Model-layer pieces of the 2D solid's Bloch / Floquet unit cells (solid_mechanics settings periodic_x / periodic_y,
bloch_kx / bloch_ky): the settings, their validation rules and the estimator flags; definition.py wires them into the
type (the 3D twins live in definition3d)."""
import math

from ...core.constants import FACES
from ...model.definition_helpers import is_axisymmetric
from ...model.definition_periodic import periodic_shift_issues, periodic_shift_param
from ...model.geometry import domain_size
from ...model.schema import FREQUENCY_RESPONSE_STUDY, Issue, Param, feature_path
from .definition_common import (EIGENFREQUENCY_STUDY, REUSED_SWEEP_HELP, STATIC_CELL_HELP, STATIC_CELL_STUDIES,
                                SUPPORT_FEATURES,
                                outer_faces, static_cell_issues, support_holders)

AXES_2D = ('x', 'y')
_ELECTRODE_FEATURES = ('electrode', 'electrode_domain')


def periodic_params_2d():
    """periodic_x / _y and bloch_kx / _ky (Bloch / Floquet unit cells: both mesh kinds, eigenfrequency)."""
    periodic = tuple(Param(
        f'periodic_{axis}', 'bool', False, label=f'Periodic {axis}',
        help=('Eigenfrequency study (a plain periodic cell, every bloch_k 0, on triangles also stationary / '
              'time_dependent): the lo and hi faces of this axis are one Bloch-periodic pair, u (with phi when '
              'piezoelectric, the u_z amplitude with axial_wavenumber) on hi = on lo times exp(-j k L) (k its bloch_k, '
              'L the window size along it, exp(+j omega t)). Tensor mesh: corner nodes paired by index (plane strain or '
              'plane stress, also piezoelectric or axial_wavenumber); triangles: matching side nodes (planar; no PML '
              'ring on these faces, an elastic PML on the other axis makes a surface-wave cell). Modes of P^H K P, P^H '
              'M P (complex Hermitian; real when every k L is a multiple of pi), shown as real part (phase 0) and u_abs '
              '= |u|. Supports and electrodes stay off these faces (one on the other axis may reach their corners); '
              'floating electrodes must not touch them. A solid that meets one of them opposite a void has a free '
              'surface there. Every bloch_k 0: a cell without supports keeps its rigid translations (a piece that does '
              'not reach the next cell every rigid motion, at any bloch_k): set target_frequency > 0 (drops them) or '
              'hold it; bloch_k 0 and piezoelectric needs a ground electrode (k != 0: none). frequency_response, '
              'piezoelectric on triangles: one period of an infinite electrode grating driven at bloch_k: voltages, '
              'charges and loads are those of this cell, the next '
              'period carries them x exp(-j k L) (k = pi / L: alternating polarity; two fingers per cell at k = 0: the '
              'usual IDT); the admittance is that of this cell (harmonic admittance per period); k L a multiple of pi: '
              'real ties, else a complex LU per frequency, sweep_method direct only. An elastic cell on triangles in a '
              'structure_coupling of pressure_acoustics also solves frequency_response: the fluid needs the same '
              'periodic axes and sets k (a sound_port angle), bloch_k here is not read then. '
              + STATIC_CELL_HELP + 'Triangles: '
              'stress_stiffening adds that static state (phase 1, whatever bloch_k is) to the modes, the bands of a '
              'crystal under built-in stress. Not with axisymmetric, '
              'generalized plane strain, geometric_nonlinearity or (elastic cells without sound) '
              'frequency_response.'),
        tip=(f'Makes the {axis} faces periodic: the model is one cell of an infinite periodic structure, such as a '
             'phononic crystal or one period of a surface acoustic wave device.\n\nFor an eigenfrequency study; '
             'on a triangle mesh without a phase step also for a stationary study, where it needs no supports (the cell '
             'keeps its size), and for the frequency response of a piezoelectric electrode grating.')) for axis in AXES_2D)
    bloch = tuple(Param(
        f'bloch_k{axis}', 'float', 0.0, label=f'Bloch wave vector {axis}', unit='rad/m', follows_parameters=True,
        visible_if=((f'periodic_{axis}', (True,)),),
        help=('Bloch wave vector of this axis (its periodic setting on): phase step exp(-j k L) per period L; k and k '
              '+ 2 pi / L are the same state; 0 = plain periodic, pi / L the zone edge. One eigenfrequency study per k '
              'gives a band diagram (example mechanics/phononic_hexagonal_bands). ' + REUSED_SWEEP_HELP),
        tip=('Phase step of the vibration from one period to the next along this axis, in radians per metre.\n\n0 '
             'means no phase step. Swept, it gives the bands of a phononic crystal; the sweep option that '
             'reuses the build then keeps the static state.')) for axis in AXES_2D)
    return (*periodic, *bloch, periodic_shift_param('Tensor meshes refuse it.'))


def periodic_axes_2d(settings_values) -> tuple:
    """Axes ('x', 'y') whose periodic_<axis> setting is on."""
    return tuple(axis for axis in AXES_2D if settings_values and settings_values.get(f'periodic_{axis}'))


def bloch_wavenumber_2d(settings_values, axis) -> float:
    value = (settings_values or {}).get(f'bloch_k{axis}', 0.0)
    return float(value) if isinstance(value, (int, float)) else 0.0


def solver_periodic_arguments(settings_values) -> dict:
    """periodic= / bloch_k= of the 2D solid solvers."""
    return {'periodic': tuple(bool(settings_values.get(f'periodic_{axis}')) for axis in AXES_2D),
            'bloch_k': tuple(bloch_wavenumber_2d(settings_values, axis) for axis in AXES_2D)}


def trivial_bloch_phase_2d(settings_values) -> bool:
    """Every periodic axis has bloch_k 0 (also without periodic axes)."""
    return all(bloch_wavenumber_2d(settings_values, axis) == 0.0 for axis in periodic_axes_2d(settings_values))


def complex_bloch_pencil_2d(settings_values) -> bool:
    """A periodic axis with bloch_k != 0: a complex Hermitian eigen pencil (k L = pi is real; the estimate does not
    tell)."""
    return bool(periodic_axes_2d(settings_values)) and not trivial_bloch_phase_2d(settings_values)


def static_periodic_cell(vctx, settings_values, triangles) -> bool:
    """A plain periodic cell solved statically: triangles, every periodic bloch_k 0, a stationary / time-dependent
    study (P^T K P of system_fem; supports optional)."""
    return bool(triangles and periodic_axes_2d(settings_values) and trivial_bloch_phase_2d(settings_values)
                and vctx.study_type in STATIC_CELL_STUDIES)


def driven_periodic_cell(vctx, settings_values, triangles) -> bool:
    """A piezoelectric cell on triangles driven at its Bloch wave vectors (frequency_response: an electrode grating)."""
    return bool(triangles and settings_values.get('piezoelectric') and periodic_axes_2d(settings_values)
                and vctx.study_type == FREQUENCY_RESPONSE_STUDY)


def _real_phases(vctx, settings_values, periodic) -> bool:
    """Every phase step of the cell is +1 or -1 (real ties: fem.periodic_constraints)."""
    lengths = domain_size(vctx.spec, vctx.parameters)
    return all(abs(math.sin(bloch_wavenumber_2d(settings_values, axis) * lengths[AXES_2D.index(axis)])) <= 1e-15
               for axis in periodic)


def sound_coupled_cell(vctx, physics_spec, settings_values, triangles) -> bool:
    """A cell on triangles whose frequency response is solved with the fluid of a pressure_acoustics physics (its
    structure_coupling names this solid): the fluid ties both and sets the Bloch wave vector."""
    return bool(triangles and periodic_axes_2d(settings_values) and vctx.study_type == FREQUENCY_RESPONSE_STUDY
                and any(other.type == 'pressure_acoustics' and feature.enabled and feature.type == 'structure_coupling'
                        and isinstance(feature.params, dict)
                        and feature.params.get('solid_physics') == physics_spec.name
                        for other in vctx.spec.physics for feature in other.features))


def bloch_issues_2d(vctx, physics_spec, settings_values, path, held_components, pml_faces, triangles):
    """Periodic axes of the 2D solid: warning per bloch_k on a non-periodic axis (ignored); errors outside the
    eigenfrequency study (a plain periodic cell on triangles also solves stationary / time_dependent, a
    piezoelectric or sound-coupled one frequency_response), for geometry axisymmetric, generalized plane strain,
    geometric nonlinearity, a PML on a periodic face, per support / electrode on a periodic face and for a cell free to
    slide with every periodic bloch_k 0 at target_frequency 0 (singular K - 0 M; guided k_z > 0 has no rigid motion); an
    info on the free directions of a static cell."""
    periodic = periodic_axes_2d(settings_values)
    issues = [Issue('warning', path, f'bloch_k{axis} = {bloch_wavenumber_2d(settings_values, axis):.4g} rad/m is '
                                     f'ignored: periodic_{axis} is off')
              for axis in AXES_2D if axis not in periodic and bloch_wavenumber_2d(settings_values, axis) != 0.0]
    issues.extend(periodic_shift_issues(vctx, physics_spec, settings_values, path))
    if not periodic:
        return issues
    names = ', '.join(periodic)
    if not (vctx.study_type == EIGENFREQUENCY_STUDY or static_periodic_cell(vctx, settings_values, triangles)
            or driven_periodic_cell(vctx, settings_values, triangles)
            or sound_coupled_cell(vctx, physics_spec, settings_values, triangles)):
        other = (' (a plain periodic cell, every bloch_k 0, on a triangle mesh also solves the stationary / '
                  'time_dependent study)' if vctx.study_type in STATIC_CELL_STUDIES else
                  ' (a cell on a triangle mesh also solves the frequency_response study when it is piezoelectric, or '
                  'coupled to a periodic fluid by a structure_coupling of pressure_acoustics)'
                  if vctx.study_type == FREQUENCY_RESPONSE_STUDY else '')
        issues.append(Issue('error', path, f'periodic axes ({names}) are solved by the {EIGENFREQUENCY_STUDY} study '
                                           f'(Bloch bands per k){other}; the {vctx.study_type} study of this periodic '
                                           'cell is not available: turn periodic_* off'))
    refused = []
    if is_axisymmetric(settings_values):
        refused.append('geometry axisymmetric')
    elif settings_values.get('out_of_plane') == 'generalized_plane_strain':
        refused.append('out_of_plane generalized_plane_strain')
    static = static_periodic_cell(vctx, settings_values, triangles)
    if settings_values.get('geometric_nonlinearity') and not static:
        refused.append('geometric_nonlinearity (stress_stiffening adds the linear static state to the modes)')
    if refused:
        issues.append(Issue('error', path, f"periodic axes ({names}) are not available with {', '.join(refused)}: turn "
                                           'those off'))
    if (driven_periodic_cell(vctx, settings_values, triangles) and not _real_phases(vctx, settings_values, periodic)
            and (vctx.spec.study.settings or {}).get('sweep_method', 'direct') != 'direct'):
        issues.append(Issue('error', path, 'a reduced frequency sweep needs bloch_k times the cell length to be a '
                                           "multiple of pi: use sweep_method 'direct'"))
    if static:
        issues.extend(static_cell_issues(vctx, physics_spec, settings_values, path, held_components, AXES_2D))
    on_pml = [face for face in pml_faces if face[0] in periodic]
    if on_pml:
        issues.append(Issue('error', path, f"pml on the periodic face(s) {', '.join(on_pml)}: a periodic side is the "
                                           'cell boundary, not an outer face; put the PML on the other axis'))
    for feature in physics_spec.features:
        if not (feature.enabled and (feature.type in SUPPORT_FEATURES or feature.type in _ELECTRODE_FEATURES)):
            continue
        faces = [face for face in outer_faces(vctx, feature, FACES) if face[0] in periodic]
        if faces:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f"{feature.type} on the periodic face(s) {', '.join(faces)}: a hold or electrode there "
                                'would contradict its periodic image; select non-periodic faces (or objects inside '
                                'the cell)'))
    guided = vctx.study_type == EIGENFREQUENCY_STUDY and bool(settings_values.get('axial_wavenumber'))
    if (vctx.study_type == EIGENFREQUENCY_STUDY and trivial_bloch_phase_2d(settings_values)
            and not settings_values.get('target_frequency') and not guided):
        held = {component for _, component in support_holders(vctx, physics_spec, held_components)}
        sliding = [axis for axis in AXES_2D if axis not in held]
        if sliding and not pml_faces:
            issues.append(Issue('error', path, f"with every periodic bloch_k 0 the cell can slide along "
                                               f"{', '.join(sliding)} (a rigid mode at 0 Hz): set target_frequency > 0 "
                                               '(the rigid modes are dropped), a bloch_k != 0 or supports'))
    return issues
