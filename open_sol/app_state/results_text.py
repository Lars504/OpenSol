"""Texts of the results views both GUIs share (Qt gui.results* / gui.helpers, browser web.results_api): display
labels, durations, study and build summaries, the out-of-date banner causes, the running sweep value / mesh
refinement level lines, the physics and field choice labels and the Parity sectors table."""
import math
import numbers

from ..model.expressions import ExpressionError, referenced_names
from ..model.schema import output_field_names
from .form_text import NO_VALUE
from .mesh_texts import physics_mesh_name, several_meshes

STALE_CHANGED = 'the model changed after the last build / run'   # out-of-date banner cause of an edit
BUILD_FAILED_REASON = 'the last build failed'   # banner cause after BuildFailed (kept by the StudyFailed that follows)
RUN_DROPPED_REASON = 'the last run failed and its results were dropped, build again'
RUN_NOTE = 'Study running: this plot shows earlier results (or none) until the run ends.'
NO_SECTORS = 'No parity sectors in the last study.'
SECTORS_TIP = ('Each row is one run of the drawn part with the mirror planes set to one combination of even and odd. '
               'The combined row is what the drawn sources give alone on the whole structure: powers, fluxes and '
               'absorbed powers are averaged over the runs and divided by their number, values linear in the field '
               '(a real or imaginary part) are averaged, and values without a valid combination (maximum, minimum, '
               'phase) show NaN.\n\n'
               'Mode and resonance studies list every run separately; nothing is combined.')


def display_label(text):
    """GUI text of a snapshot / field label: the ASCII 'lambda = <nm> nm' of core.wavelengths as 'λ = <nm> nm' (the
    results choices' wording); None / '' unchanged. Labels stay ASCII in the model (snapshot matching, files)."""
    return text.replace('lambda = ', 'λ = ') if text else text


def format_duration(seconds) -> str:
    """Wall-clock duration as '12.3 s', '4 min 05 s' or '2 h 07 min' (log, toolbar, Results line); NO_VALUE when not
    a finite number."""
    if not isinstance(seconds, numbers.Real) or isinstance(seconds, bool) or not math.isfinite(seconds):
        return NO_VALUE
    seconds = max(0.0, float(seconds))
    if seconds < 60.0:
        return f'{seconds:.1f} s'
    whole_seconds = int(round(seconds))
    if whole_seconds < 3600:
        return f'{whole_seconds // 60} min {whole_seconds % 60:02d} s'
    return f'{whole_seconds // 3600} h {(whole_seconds % 3600) // 60:02d} min'


def study_summary_text(summary, duration_text) -> str:
    """'Study completed: 120 steps in 4.2 s', counted in the summary's tick_unit (as the run log)."""
    from ..model.study import tick_count_text   # model.study imports the builder: only when a summary is shown
    return f"Study {summary.get('status', 'completed')}: {tick_count_text(summary)} in {duration_text}"


def study_finished_text(summary) -> str:
    """Results message line after a finished study: the summary text, and why no session is left when it was lost."""
    text = study_summary_text(summary, format_duration(summary.get('wall_time')))
    lost = study_lost_reason(summary)
    return f'{text}; {lost}' if lost else text


def study_lost_reason(summary) -> str:
    """Why a finished study left no session (its last sweep value / mesh refinement level failed), '' otherwise."""
    if not summary or summary.get('session_live', True):
        return ''
    if summary.get('convergence'):
        return 'the last mesh refinement level failed, only the convergence table is available'
    return 'the last sweep value failed, only the sweep table is available'


def built_cells_text(summary):
    """'412 × 210 cells' of a BuildSummary; with several meshes "mesh 'm' 412 × 210 cells; mesh 'h' 1,200 elements"."""
    mesh_records = getattr(summary, 'meshes', None) or []
    if len(mesh_records) > 1:   # one size per built mesh
        return '; '.join(f"mesh '{record['name']}' " + (f"{record['elements']:,} elements"
                                                        if record.get('elements') is not None else
                                                        ' × '.join(map(str, record.get('shape') or ())) + ' cells')
                         for record in mesh_records)
    z_count = f' × {summary.nz}' if summary.nz > 1 else ''
    return f'{summary.nx} × {summary.ny}{z_count} cells'


def built_text(summary):
    """Results message line after a build."""
    return (f'Built: {built_cells_text(summary)}, {len(summary.fields)} fields, '
            f'{len(summary.feature_results)} feature results')


def out_of_date_text(built_spec, lost_reason):
    """Out-of-date banner: the session loss cause while no results spec is held, else an edit."""
    cause = lost_reason if built_spec is None and lost_reason else STALE_CHANGED
    return f'Results out of date: {cause}.'


def sweep_step_text(index, count, parameter, value):
    """Running sweep line 'Sweep 2/5: width = 3e-07'."""
    return f'Sweep {index + 1}/{count}: {parameter} = {float(value):.6g}'


def refinement_text(level, max_levels, summary):
    """'Mesh refinement level k of at most n: <cells>' while a mesh refinement run builds / runs level k."""
    return (f"Mesh refinement level {level}{' (the model meshes)' if level == 0 else ''} of at most {max_levels}: "
            f'{built_cells_text(summary)}')


def physics_text(spec, registry, name):
    """'name (type label)' of a physics of the built model (the name alone when its type is unknown), plus
    " – mesh 'm'" when the model has several meshes."""
    mesh_name = physics_mesh_name(spec, name) if several_meshes(spec) else ''
    mesh_text = f" – mesh '{mesh_name}'" if mesh_name else ''
    try:
        label = registry.physics_type(spec.physics_by_name(name).type).label
    except KeyError:
        return f'{name}{mesh_text}'
    return f'{name} ({label}){mesh_text}'


def field_choice_text(info):
    """Field choice label 'label [unit]' of a FieldInfo (no unit for '' / '1')."""
    return info.label + (f' [{info.unit}]' if info.unit and info.unit != '1' else '')


def field_list_tip(spec, physics):
    """Tooltip of the field choice: the mesh of physics when the model has several, else ''."""
    mesh_name = physics_mesh_name(spec, physics) if physics is not None and several_meshes(spec) else ''
    return f"Fields of {physics} on its mesh '{mesh_name}'" if mesh_name else ''


def field_mesh_name(field_data, spec) -> str:
    """Mesh a FieldData lives on: its own `mesh`, else its physics' mesh in spec (the built spec)."""
    return getattr(field_data, 'mesh', '') or physics_mesh_name(spec, field_data.physics)


def field_title(field_data, spec, level_text=''):
    """Title of a shown field map: 'physics: label (unit)  |  λ = ...  |  mesh 'm'  |  level k'."""
    info = field_data.info
    unit = f' ({info.unit})' if info.unit and info.unit != '1' else ''
    time_text = f'  |  {display_label(field_data.time_label)}' if field_data.time_label else ''
    mesh_name = field_mesh_name(field_data, spec) if several_meshes(spec) else ''
    mesh_text = f"  |  mesh '{mesh_name}'" if mesh_name else ''
    level = (f'  |  {level_text}' if level_text and not str(field_data.time_label or '').startswith('level ')
             else '')
    return f'{field_data.physics}: {info.label}{unit}{time_text}{mesh_text}{level}'


def evaluation_mesh(spec, registry, expression) -> str:
    """Mesh a derived-value expression is evaluated on: that of the first physics in model order whose output fields
    it names; the default mesh when it names none; '' when unknown."""
    try:
        names = referenced_names(expression) if isinstance(expression, str) else set()
    except ExpressionError:
        names = set()
    field_physics = output_field_names(spec, registry)
    named = {field_physics[name][0] for name in names if name in field_physics}
    first = next((physics.name for physics in spec.physics if physics.name in named), None)
    if first is None:
        return spec.meshes[0].name if spec.meshes else ''
    return physics_mesh_name(spec, first)


# ---- parity sectors ----
def sector_number(values, index):
    """'%.6g' text of values[index] for the Parity sectors table ('' when missing, 'NaN' when not finite)."""
    try:
        value = float(values[index])
    except (IndexError, TypeError, ValueError):
        return ''
    return f'{value:.6g}' if math.isfinite(value) else 'NaN'


def sectors_table(summary):
    """(info text, headers, rows) of the Parity sectors tab from a study summary (no rows without sectors)."""
    summary = summary or {}
    sectors = summary.get('parity_sectors')
    if not sectors:
        return NO_SECTORS, [], []
    names = list(sectors.get('derived') or {})
    snapshot_sectors = list(sectors.get('snapshot_sectors') or [])
    labels = list(sectors.get('labels') or [])
    rows = [[label, status, str(snapshot_sectors.count(label)),
             *(sector_number(sectors['derived'][name], index) for name in names)]
            for index, (label, status) in enumerate(zip(labels, sectors.get('status') or []))]
    if sectors.get('combined'):
        derived = summary.get('derived') or {}
        rows.append(['combined', summary.get('status', ''), str(snapshot_sectors.count('')),
                     *(sector_number([derived.get(name, math.nan)], 0) for name in names)])
    sweep = summary.get('sweep')
    sweep_text = (f"; sweep: the last value ({sweep['parameter']} = {float(sweep['values'][-1]):.6g}), every value in "
                  'the Sweep tab') if sweep and sweep.get('values') else ''
    info = (f"{len(labels)} sector runs over the mirror faces {', '.join(sectors.get('faces') or [])}"
            f"{'' if sectors.get('combined') else ' (not combined)'}{sweep_text}")
    return info, ['Sector', 'Status', 'Snapshots', *names], rows
