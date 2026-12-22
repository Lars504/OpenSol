"""Model feature 'beam_envelope' of em_fdfd_3d on tetrahedra (frequency_domain): the driven solve as the unidirectional
beam envelope E = A exp(-j k . x) (fem_envelope3d), k from a direction and phase index or from a wave port's mode;
params, apply, validation and memory estimate; definition_fdfd3d appends ENVELOPE_FEATURES."""
import math

import numpy as np

from ...core.constants import FACES_3D, TETRAHEDRON_MESH
from ...core.memory_estimate import COMPLEX128_BYTES, MemoryEstimate
from ...fem.assembly3d import STREAM_ELEMENTS
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_DOMAIN_STUDY, FeatureType, Issue, Param, feature_path,
                             refusal_issue, resolve_values)
from .boundaries3d import AXES, judged_check
from .definition_fem_ports3d import WAVE_PORT
from .fem_envelope3d import VARYING_PHASE_CONSEQUENCE, WAVE_VECTOR_SOURCES, BeamEnvelope3D

BEAM_ENVELOPE = 'beam_envelope'
# features whose output reads the field itself (not phase-free) or whose load the envelope has no form of
ENVELOPE_REFUSED = {'volume_current': 'its envelope load oscillates inside the elements',
                    'lumped_port': 'its voltage and current read the field itself',
                    'far_field': 'the far-field transform reads the field itself'}
_DIRECTION = (('wave_vector_source', ('direction',)),)
_PORT = (('wave_vector_source', ('port',)),)
_PARALLEL_RTOL = 1e-9       # |d x axis| below this: the direction is along a port axis
_LOCAL_ENTRIES = 400        # degree-2 Nedelec element block (20 x 20)

_PARAMS = (
    Param('wave_vector_source', 'choice', 'port', label='Wave vector from', choices=WAVE_VECTOR_SOURCES,
          choice_labels=(('port', 'A wave port mode'), ('direction', 'Direction and phase index')),
          help="port: k = Re(beta) of mode port_mode of the wave port named in 'port', along that port's inward "
               'normal, at every frequency (the mode solved first); direction: k = phase_index omega / c0 along '
               '(direction_x, direction_y, direction_z).',
          tip='Where the fast phase of the beam comes from: the guided mode of a port, or a direction you give.'),
    Param('port', 'str', '', label='Port', visible_if=_PORT,
          help='Name of the wave_port feature whose mode propagation constant gives k.',
          tip='The wave port whose guided mode sets the phase of the beam.'),
    Param('port_mode', 'int', 1, label='Port mode', min=1, visible_if=_PORT,
          help="1-based mode of that port (it must propagate at every study wavelength; <= the port's n_modes).",
          tip='Which mode of the port sets the phase; 1 is its first mode.'),
    *(Param(f'direction_{axis}', 'float', 1.0 if axis == 'x' else 0.0, label=f'Direction {axis}', unit='1',
            visible_if=_DIRECTION,
            help='Component of the propagation direction (normalised; not all zero). Every wave port axis must be '
                 'parallel to it.',
            tip=f'{axis} component of the direction the beam travels in.') for axis in AXES),
    Param('phase_index', 'float', 1.0, label='Phase index', unit='1', min=0.0, min_exclusive=True,
          visible_if=_DIRECTION,
          help='n of k = n omega / c0 (the effective index of the guided wave; the envelope then varies with the '
               'mismatch beat 2 pi / |k_true - k|, which the mesh must resolve).',
          tip='Effective index of the wave: the closer to the true value, the coarser the mesh along the beam can be.'),
)

_DESCRIPTION = (
    'Unidirectional beam-envelope formulation of the driven frequency_domain solve on tetrahedra: E = A exp(-j k . x) '
    'with a constant wave vector k per frequency, so the Nedelec unknowns are the envelope A, which varies slowly '
    'when k matches the propagation: a guide or beam many wavelengths long can be meshed with a few elements per '
    'beat length 2 pi / |k_true - k| along k (transverse: the profile as usual). Weak form (trial A e^{-j k.x}, test '
    'W e^{+j k.x}): the curl-curl blocks gain j (G - G^T) + C, G = int curl W . nu (k x W), C = int (k x W) . nu (k x '
    'W) (window and PML shell); mass, surface-impedance and port terms are unchanged, the operator is Hermitian-like '
    '(general LU). Wave ports need their axis along k (their loads and amplitudes take the face phase, exact), so S '
    'parameters, Touchstone and the ports are as for the full field; point dipoles load exactly (e^{+j k.x0}). The '
    'shown and sampled fields are physical (A e^{-j k.x}; H from curl A - j k x A). Unidirectional: a wave reflected '
    'against k varies as e^{+2 j k.x} in A and is resolved only on a wavelength mesh (no bidirectional two-envelope '
    'form). Refused: eigenfrequency study, periodic faces, volume_current, lumped_port, far_field, the nedelec_krylov '
    'linear solver, adaptive mesh refinement (uniform refinement works). surface_impedance losses (|E|^2) stay valid.')


def _apply_beam_envelope(ctx, solver, feature_spec, values, selection):
    if values['wave_vector_source'] == 'port':
        envelope = BeamEnvelope3D('port', port=values['port'], mode=int(values['port_mode']) - 1,
                                  label=feature_spec.name, model_check=judged_check(ctx.domain))
    else:
        envelope = BeamEnvelope3D('direction', direction=tuple(values[f'direction_{axis}'] for axis in AXES),
                                  phase_index=values['phase_index'], label=feature_spec.name,
                                  model_check=judged_check(ctx.domain))
    solver.set_beam_envelope(envelope)
    return envelope


# ---- validation ----
def _feature_values(vctx, physics_spec, feature):
    """Resolved values of an enabled feature of the physics, None when they do not resolve (reported there)."""
    try:
        feature_type = vctx.registry.physics_type(physics_spec.type).feature_type(feature.type)
        return resolve_values(feature_type.params, feature.params if isinstance(feature.params, dict) else {},
                              vctx.parameters)
    except (ValueError, KeyError, TypeError):
        return None


def _port_axis(values) -> int:
    """Normal axis index of a wave_port's resolved values."""
    return AXES.index(values['face'][0] if values['location'] == 'outer_face' else values['normal'])


def _settings_issues(vctx, physics_spec, path):
    try:
        settings = resolve_values(vctx.registry.physics_type(physics_spec.type).settings, physics_spec.settings or {},
                                  vctx.parameters)
    except (ValueError, KeyError, TypeError):
        return []
    periodic = [face for face in FACES_3D if settings.get(f'bc_{face}') == 'periodic']
    if periodic:
        return [Issue('error', path, f"beam_envelope does not combine with periodic faces ({', '.join(periodic)}): a "
                                     'Bloch phase and an envelope phase on one axis are not built')]
    return []


def _solver_issues(vctx, physics_spec, path):
    resolved = (vctx.solvers(physics_spec) or {}).get('linear')
    if resolved is not None and resolved.solver_type.name == 'nedelec_krylov':
        return [Issue('error', path, 'beam_envelope needs a sparse_direct linear solver: the nedelec_krylov '
                                     "smoother assumes the plain curl's gradient null space")]
    adaptation = getattr(vctx.spec.study, 'adaptation', None)
    if adaptation is not None and adaptation.method == 'adaptive':
        return [Issue('error', path, 'beam_envelope has no mesh error indicator (it reads the full field): use '
                                     "adaptation method 'uniform' or no refinement")]
    return []


def _port_issues(vctx, physics_spec, path, values):
    """The wave-vector port exists (enabled wave_port, mode within its n_modes); every port axis parallel to k."""
    ports = {feature.name: _feature_values(vctx, physics_spec, feature) for feature in physics_spec.features
             if feature.enabled and feature.type == WAVE_PORT}
    issues = []
    if values['wave_vector_source'] == 'port':
        name = values['port']
        if name not in ports:
            return [Issue('error', path, f"wave vector port '{name}' is not an enabled wave_port feature of this "
                                         f"physics (ports: {', '.join(sorted(ports)) or 'none'})")]
        if ports[name] is None:
            return []
        if int(values['port_mode']) > int(ports[name]['n_modes']):
            issues.append(Issue('error', path, f"port_mode {values['port_mode']} exceeds the n_modes "
                                               f"{ports[name]['n_modes']} of wave port '{name}'"))
        axis = np.eye(3)[_port_axis(ports[name])]
    else:
        direction = np.array([float(values[f'direction_{axis}']) for axis in AXES])
        norm = float(np.linalg.norm(direction))
        if not (math.isfinite(norm) and norm > 0.0):
            return [Issue('error', path, 'the direction must be finite and not all zero')]
        axis = direction / norm
    for port, port_values in ports.items():
        if port_values is None:
            continue
        normal = np.eye(3)[_port_axis(port_values)]
        if float(np.linalg.norm(np.cross(axis, normal))) > _PARALLEL_RTOL:
            issues.append(refusal_issue(vctx.spec, path, f"wave port '{port}' (axis {AXES[_port_axis(port_values)]}) "
                                        'is not parallel to the envelope wave vector: its face would see a varying '
                                        'envelope phase (ports must lie across the beam)', VARYING_PHASE_CONSEQUENCE))
    return issues


def _validate_beam_envelope(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    study = vctx.spec.study.type
    if study == EIGENFREQUENCY_STUDY:
        return [Issue('error', path, 'beam_envelope is a driven (frequency_domain) formulation: the eigenfrequency '
                                     'study has no envelope form; disable it')]
    issues = []
    if study != FREQUENCY_DOMAIN_STUDY:
        issues.append(Issue('warning', path, f'beam_envelope acts only in a {FREQUENCY_DOMAIN_STUDY} study; the '
                                             f'{study} study ignores it'))
    enabled = [feature for feature in physics_spec.features if feature.enabled]
    if sum(feature.type == BEAM_ENVELOPE for feature in enabled) > 1:
        issues.append(Issue('error', path, 'at most one enabled beam_envelope per physics'))
    for feature in enabled:
        if feature.type in ENVELOPE_REFUSED:
            issues.append(Issue('error', path, f"feature '{feature.name}' ({feature.type}) is refused with "
                                               f'beam_envelope: {ENVELOPE_REFUSED[feature.type]}'))
    issues += _settings_issues(vctx, physics_spec, path) + _solver_issues(vctx, physics_spec, path)
    return issues + _port_issues(vctx, physics_spec, path, values)


# ---- memory ----
def _memory_estimate(values, n_selected_cells, mesh):
    """Host: the envelope element blocks of one streamed assembly chunk (complex128, degree 2: an upper figure for
    linear elements) and the complex curl blocks they are summed into (the plain curl blocks of real 1 / mu are
    real)."""
    if mesh is None or mesh.kind != TETRAHEDRON_MESH:
        return MemoryEstimate.from_items(())
    chunk = min(int(mesh.n_elements), STREAM_ELEMENTS)
    return MemoryEstimate.from_items((), host_items=(
        ('beam envelope element blocks of one streamed chunk (20 x 20 complex128 per element, and the complex '
         'curl-block sum)', 2 * chunk * _LOCAL_ENTRIES * COMPLEX128_BYTES),))


ENVELOPE_FEATURES = (
    FeatureType(BEAM_ENVELOPE, 'Beam envelope', 'domain_condition', None, params=_PARAMS, description=_DESCRIPTION,
                summary='Solves for the slowly varying envelope of a beam or guided wave instead of the full field, so '
                        'structures many wavelengths long need only a coarse mesh along the beam.',
                apply=_apply_beam_envelope, validate=_validate_beam_envelope, memory_estimate=_memory_estimate,
                grids=(TETRAHEDRON_MESH,)),
)
