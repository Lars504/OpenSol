"""Solve methods of the FDTD physics (em_fdtd_ez / _hz, em_fdtd_3d; core.solve_method): the time loop of a
time_dependent study and the pulse of a frequency_domain (harmonic FDTD) study, built by their memory estimators over
the item labels they book. Pure Python (GUI-thread safe)."""
import math

from ...core.constants import FACE_LABELS, FACE_LABELS_3D
from ...core.solve_method import HeldObject, MethodStep, SolveMethod
from ...core.time_estimate import explicit_step_label
from ...model.schema import FREQUENCY_DOMAIN_STUDY

# recipe labels of the explicit Yee engines (core.time_estimate.explicit_step_estimate) and the run-time items it
# names by them, which a method step prices its work by
YEE_2D_RECIPE, YEE_3D_RECIPE = 'Yee', 'Yee 3D'
YEE_2D_STEP_ITEM, YEE_3D_STEP_ITEM = explicit_step_label(YEE_2D_RECIPE), explicit_step_label(YEE_3D_RECIPE)
# features correcting E after its update in their cells (fdtd_nonlinear / fdtd_gain; 2D only)
_MEDIA_TEXTS = {'nonlinear_medium': 'nonlinear', 'gain_medium': 'gain'}


def fdtd_solve_method(context, settings_values, mesh, *, study_values, step_item, coefficients_text,
                      traces=((), ()), absorption=('', ''), harmonic='', poles=False, bloch=False) -> SolveMethod:
    """SolveMethod of an FDTD physics in its study (time_dependent: the time loop; frequency_domain: the pulse) over
    the labels its estimator books: study_values = the resolved study settings, step_item = the recipe's step item,
    coefficients_text = what the build computes per cell (completing 'The build ...'), traces = point_trace_items'
    (run, host) labels (host: the times, then one resonance analysis), absorption = (last window run item, transfer
    transient item) while absorption is tracked, harmonic = the accumulators' run item, poles / bloch: dispersive
    poles booked / a Bloch phase stepping a second field set."""
    three_d = getattr(mesh, 'dz_cells', None) is not None   # MeshEstimate: None in 2D
    shape = (int(mesh.nx), int(mesh.ny)) + ((int(mesh.nz),) if three_d else ())
    cells = int(mesh.n_cells)
    dt = float(mesh.dt) if mesh.dt else 0.0
    pulsed = context.spec.study.type == FREQUENCY_DOMAIN_STUDY
    wavelengths = _study_wavelengths(context) if pulsed else ()
    features = _enabled_features(context)
    sources = _labels(features, lambda feature_type: feature_type.category == 'source')
    recorders = _labels(features, lambda feature_type: feature_type.category in ('probe', 'monitor'))
    media = sorted({_MEDIA_TEXTS[feature.type] for feature, _ in features if feature.type in _MEDIA_TEXTS})
    face_labels = FACE_LABELS_3D if three_d else FACE_LABELS
    absorbing = {face: int(cells_) for face, cells_ in mesh.npml_sides.items()
                 if cells_ and settings_values.get(f'bc_{face}') == 'cpml'}
    trace_run, trace_host = (tuple(labels) for labels in traces)

    steps = [_fields_step(pulsed, study_values, step_item, cells, dt, float(mesh.dx_min),
                          float(settings_values.get('courant_factor') or 0.0), bloch)]
    if sources:
        steps.append(MethodStep(
            'sources', 'Add the sources',
            f'Every step each source adds its current to the field it drives, right after that field is updated: '
            f'{sources}.'
            + (' They all send the same short pulse.' if pulsed else '')))
    if poles or media:
        corrected = ' and '.join(media + ['dispersive'] * bool(poles))
        steps.append(MethodStep(
            'materials', 'Update the currents inside the materials' + (' (Drude, Lorentz)' if poles else ''),
            f'In the cells of the {corrected} materials a current follows the field every step and corrects the '
            'electric field there.',
            terms=('drude_lorentz',) if poles else ()))
    if absorbing:
        thinnest, thickest = min(absorbing.values()), max(absorbing.values())
        thickness = f'{thinnest}-cell' if thinnest == thickest else f'{thinnest} to {thickest} cell'
        faces = ', '.join(face_labels.get(face, face).lower() for face in absorbing)
        steps.append(MethodStep(
            'layers', 'Absorb the outgoing waves (perfectly matched layer)',
            f'In the {thickness} layers outside the {faces} the fields are damped as they update, so waves leave the '
            'model without reflecting.',
            terms=('pml',)))
    if pulsed:
        steps.append(_accumulate_step(harmonic, wavelengths, cells))
    if recorders or trace_run or trace_host[:1]:
        steps.append(MethodStep(
            'record', 'Record the probes and monitors',
            f'After each step {recorders or "the probes"} take their values: a probe keeps the field over time, a '
            'monitor adds it to its spectra at its wavelengths.',
            terms=('dft',) if recorders else (),
            creates=trace_run + trace_host[:1]))
    window, transfer = absorption
    if window or transfer:
        steps.append(MethodStep(
            'absorbed', 'Sum the absorbed energy',
            'Every step adds the energy the field leaves in the lossy cells. A coupling or result reads it as the mean '
            'absorbed power since its last read.',
            creates=tuple(label for label in (window,) if label)
            + tuple(HeldObject(label, until='absorbed') for label in (transfer,) if label)))
    if pulsed:
        steps.append(MethodStep(
            'normalise', 'Divide by the spectrum of the pulse',
            f'When the pulse has died out, each of the {len(wavelengths) or "study"} wavelength maps is divided by the '
            "pulse's own spectrum there: the field of a steady source at that wavelength, as a frequency-domain solve "
            'gives it. Each wavelength becomes one snapshot without another run.'))
    if trace_host[1:]:
        steps.append(MethodStep(
            'resonances', 'Find the resonances in the probe signals (harmonic inversion)',
            'After the run each resonance monitor fits its recorded signal by a few decaying oscillations: their '
            'frequencies and Q factors.',
            terms=('harmonic_inversion',),
            creates=tuple(HeldObject(label, until='resonances') for label in trace_host[1:])))
    size = ' x '.join(str(count) for count in shape)
    set_up = (f'The fields sit on the {size} = {cells:,} cells, absorbing layers included. The build '
              f'{coefficients_text}, checks that the time step is stable in every cell and calibrates the sources: '
              'nothing is solved, the study only steps.')
    return SolveMethod(tuple(steps), set_up=set_up)


def _fields_step(pulsed, study_values, step_item, cells, dt, dx_min, courant_factor, bloch) -> MethodStep:
    """The Yee update step: how many steps of what size and why that size; the pulse's stop rule in a frequency_domain
    study."""
    limit = (f'the longest step for which light does not cross the smallest cell ({_length_text(dx_min)}) in one step'
             + (f', times {courant_factor:.3g}' if 0.0 < courant_factor < 1.0 else ''))
    update = ('Each step updates the magnetic field from the electric field around it, then the electric field from '
              f'the magnetic field, in all {cells:,} cells.')
    if bloch:
        update += ' With the Bloch phase a second, imaginary copy of the fields is updated too.'
    terms = ('yee', 'courant') + (('bloch',) if bloch else ())
    if pulsed:
        max_duration = _number(study_values.get('max_duration'))
        shutoff = _number(study_values.get('auto_shutoff'))
        stop = (f' It stops when the field energy has fallen to {shutoff:.0e} of its peak after the sources end'
                if shutoff else ' It stops when the field has died out')
        if max_duration and dt:
            stop += (f', at the latest after {_time_text(max_duration)} '
                     f'({math.ceil(max_duration / dt - 1e-9):,} steps)')
        return MethodStep(
            'fields', 'Send one short pulse through the model (Yee leap-frog)',
            f'The fields advance in steps of {_time_text(dt)}, {limit}.{stop}. {update}',
            terms=terms, work=(step_item,))
    duration = _number(study_values.get('duration'))
    count = (f'The {_time_text(duration)} are covered in {int(round(duration / dt)):,} steps of {_time_text(dt)}'
             if duration and dt else f'Steps of {_time_text(dt)}' if dt else 'Steps')
    return MethodStep('fields', 'Advance the fields by one time step (Yee leap-frog)', f'{count}: {limit}. {update}',
                      terms=terms, work=(step_item,))


def _accumulate_step(harmonic, wavelengths, cells) -> MethodStep:
    """The harmonic accumulators' step of a frequency_domain study (harmonic_fdtd.HarmonicAccumulator)."""
    count = len(wavelengths)
    band = (f', {_length_text(min(wavelengths))} to {_length_text(max(wavelengths))}' if count > 1
            else f' at {_length_text(wavelengths[0])}' if count else '')
    return MethodStep(
        'accumulate', 'Collect the field at each wavelength (running Fourier transform)',
        f'Every few steps the field of each of the {cells:,} cells is added into one complex map per study '
        f"wavelength ({count or 'every'} wavelength{'s' if count != 1 else ''}{band}).",
        terms=('dft',), creates=(harmonic,) if harmonic else ())


def _study_wavelengths(context) -> tuple:
    """Solved wavelengths [m] of the frequency_domain study (() when they do not resolve: validate reports)."""
    from .definition_common import _study_wavelengths as solved_wavelengths
    try:
        return tuple(solved_wavelengths(context.spec, context.parameters, context.registry))
    except (KeyError, ValueError, TypeError):
        return ()


def _enabled_features(context) -> list:
    """[(FeatureSpec, FeatureType)] of the physics' enabled features its type knows (validate reports the others)."""
    try:
        known = {feature_type.name: feature_type
                 for feature_type in context.registry.physics_type(context.physics_spec.type).features}
    except KeyError:
        return []
    return [(feature, known[feature.type]) for feature in context.physics_spec.features
            if feature.enabled and feature.type in known]


def _labels(features, wanted) -> str:
    """The GUI labels of the features whose type passes `wanted`, lower case, each once with its count."""
    counts = {}
    for _, feature_type in features:
        if wanted(feature_type):
            label = (feature_type.label or feature_type.name).lower()
            counts[label] = counts.get(label, 0) + 1
    return ', '.join(f'{count} x {label}' if count > 1 else label for label, count in counts.items())


def _number(value) -> float:
    """A resolved study value as a float (0 when missing or not numeric)."""
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else 0.0


def _time_text(seconds) -> str:
    """A duration in ps / fs / as (3 significant digits)."""
    for scale, unit in ((1e-9, 'ns'), (1e-12, 'ps'), (1e-15, 'fs')):
        if seconds >= scale:
            return f'{seconds / scale:.3g} {unit}'
    return f'{seconds / 1e-18:.3g} as'


def _length_text(metres) -> str:
    """A length in mm / um / nm (3 significant digits)."""
    for scale, unit in ((1e-3, 'mm'), (1e-6, 'um'), (1e-9, 'nm')):
        if metres >= scale:
            return f'{metres / scale:.3g} {unit}'
    return f'{metres / 1e-12:.3g} pm'
