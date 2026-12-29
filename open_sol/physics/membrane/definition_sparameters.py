"""Model feature 'sparameters' of the membrane type: the complete S matrix between the guided modes of every port in one
frequency_response run (runtime: port_sparameters.py), in the shared core.sparameters format with a Touchstone export;
its validation and memory estimate. Light at import."""
from dataclasses import replace

from ...core.constants import FACES, TRIANGLE_MESH
from ...core.memory_estimate import COMPLEX128_BYTES
from ...model.definition_helpers import EXPORT_CLASH_NOTE, SPARAMETER_EXPORT_PARAMS
from ...model.geometry import expand_entities
from ...model.schema import FREQUENCY_RESPONSE_STUDY, FeatureType, Issue, feature_path, refusal_issue
from .port_sparameters import LOAD_COLUMNS, beside_mirror_texts

SPARAMETERS = 'sparameters'
LOADS_ITEM = 'S-parameter loads and solutions of the port modes (complex128)'
_MIRROR_FEATURES = ('symmetry', 'antisymmetry')

_PARAMS = tuple(replace(param, default='MHz') if param.name == 'frequency_unit' else param
                for param in SPARAMETER_EXPORT_PARAMS)
_DESCRIPTION = (
    'Complete S matrix between the guided modes of every enabled port (film and plate ports) at every frequency of a '
    f'{FREQUENCY_RESPONSE_STUDY} study, in the shared core.sparameters format. Each frequency is factorised once, as '
    'without this feature, and every guided mode of every port is one more solve on that factor; the incident modes and '
    "forces of the model do not enter S (they drive the shown field and the ports' own results, so a model of ports "
    "alone needs none). Ports '<port>:<mode>' with the mode numbers of the port results, but of every guided mode "
    "whatever mode_count is; reference planes = the port faces, each mode real > 0 where it first reaches half its peak "
    'from the start of the face, so a straight guide of length d gives exp(-j beta d). Guided: beta^2 > 0 and a power '
    'flux; a matrix has the same ports at every frequency, so only the modes guided at every solved frequency are kept, '
    'modes guided at some are left out (left_out_modes, sparameter_source; power_sum lacks their power there) and a run '
    'with none is an error: split a sweep at a cut-off to keep more modes. Power-normalised: |S_ij|^2 = power transfer '
    '(film: S_ij = b_i sqrt(beta_i / beta_j) for equal tension). S = S^T to round-off, with losses too; without loss and '
    'without a mode left out every power_sum is 1. In a guide with loss the normalisation is the complex product of the '
    'mode with its reverse, so |S_ij|^2 is the power transfer to first order in the loss. Half models: every port '
    'must end on every symmetry / antisymmetry face; the matrix is that of the whole device between the modes of the '
    "mirror's parity (film ports: numbered on the unfolded guide). Two pieces joined at a straight guide connect in "
    'circuit.sparameter_network (tabulated(Results.sparameters(...))) when the guide between them is long enough for '
    "the evanescent modes to die out. Result 'table', one row per frequency (ascending): frequency [Hz], S<i>_<j>_re / "
    '_im; arrays frequency, s_re / s_im (f, n, n), wavelength (of light, of no use here); labels, port_modes, '
    'reference_planes, normalization (power), references (nominal 50 ohm), measured_ports, phase_reference, power_sum (f, '
    'n) = sum_i |S_ij|^2, reciprocity_residual (f,) = max |S - S^T| / max |S|, left_out_modes; export_file / export_text '
    f"('<feature>.s<n>p', with export on; {EXPORT_CLASH_NOTE}). At most one per physics; not with parity_sectors.")


def _enabled(physics_spec, *types) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type in types]


def sparameter_modes(context) -> int:
    """Guessed further solves per frequency of an enabled sparameters feature: mode_count per port (0 without one)."""
    if not _enabled(context.physics_spec, SPARAMETERS):
        return 0
    counts = [(port.params or {}).get('mode_count') for port in _enabled(context.physics_spec, 'port')]
    return sum(int(count) if isinstance(count, (int, float)) else 3 for count in counts)


def sparameter_host_items(context, dofs) -> list:
    """[(label, bytes)] of the load and solution blocks (port_sparameters.PortScattering.record), [] without the
    feature."""
    columns = min(sparameter_modes(context), LOAD_COLUMNS)
    return [(LOADS_ITEM, 3 * COMPLEX128_BYTES * columns * int(dofs))] if columns else []


def _apply(ctx, solver, feature_spec, values, selection):
    if ctx.domain.grid_kind != TRIANGLE_MESH:
        raise ValueError(f"sparameters '{feature_spec.name}': triangle meshes only")
    if ctx.study_type != FREQUENCY_RESPONSE_STUDY:
        return None   # nothing to record: the result says so (result_studies)
    return solver.add_port_scattering(feature_spec.name), dict(values)


def _result(session, solver, runtime, feature_spec, options) -> dict:
    """sparameter_result of PortScattering.sparameters with its checks (_DESCRIPTION)."""
    from ...core.sparameters import sparameter_result
    if runtime is None:
        raise ValueError(f"not solved yet: sparameters '{feature_spec.name}' needs a {FREQUENCY_RESPONSE_STUDY} study")
    scattering, values = runtime
    network, checks = scattering.sparameters()
    result = sparameter_result(network, feature_spec.name if values['export'] else None, version=values['version'],
                               data_format=values['data_format'], frequency_unit=values['frequency_unit'])
    result.update(checks)
    return result


def _outer_faces(vctx, features) -> list:
    """Outer faces the features select ([] for a selection its own checks refuse)."""
    faces = set()
    for feature in features:
        try:
            faces.update(name for name in expand_entities(vctx.spec, feature.selection) if name in FACES)
        except (ValueError, KeyError, TypeError):   # reported by the selection checks
            continue
    return sorted(faces)


def _validate(vctx, physics_spec, feature_spec, values):
    """Errors without a port, for a second sparameters feature and with parity_sectors; the refusal of a port that faces
    a mirror plane (a port beside one: the run, which knows the guide walls); info for a half model."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    ports = _enabled(physics_spec, 'port')
    if not ports:
        issues.append(Issue('error', path, "S-parameters need the ports of the membrane: add a 'port' feature per "
                                           'outer guide'))
    others = [feature.name for feature in _enabled(physics_spec, SPARAMETERS) if feature.name != feature_spec.name]
    if others:
        issues.append(Issue('error', path, f"'{others[0]}' is a second enabled sparameters feature: one per physics (it "
                                           'holds every port)'))
    if vctx.study_type == FREQUENCY_RESPONSE_STUDY and (vctx.spec.study.settings or {}).get('parity_sectors'):
        issues.append(Issue('error', path, 'sparameters and the study setting parity_sectors do not go together: S does '
                                           'not depend on the source. Turn parity_sectors off; run the whole model, or '
                                           'a half model per symmetry type'))
    mirrors = _outer_faces(vctx, _enabled(physics_spec, *_MIRROR_FEATURES))
    if not mirrors:
        return issues
    facing = [port.name for port in ports
              if any(face[0] == mirror[0] for face in _outer_faces(vctx, [port]) for mirror in mirrors)]
    if facing:
        issues.append(refusal_issue(vctx.spec, path, *beside_mirror_texts(facing, mirrors)))
    issues.append(Issue('info', path, f"mirror faces {', '.join(mirrors)}: the matrix holds only the modes of the "
                                      "mirrors' parity"))
    return issues


SPARAMETERS_FEATURE = FeatureType(
    SPARAMETERS, 'S-parameters', 'monitor', None, params=_PARAMS, result_kind='table', description=_DESCRIPTION,
    summary='Collects the scattering parameters between the guided modes of all ports at every solved frequency, in one '
            'run, and writes them to a Touchstone file.',
    apply=_apply, result=_result, validate=_validate, grids=(TRIANGLE_MESH,),
    result_studies=(FREQUENCY_RESPONSE_STUDY,))
