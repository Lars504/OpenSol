"""The cut planes on which a run shows a 3D field: the study's stored cuts, else a plane through the structure.

One choice for the figures, the web pages and the summary ('pictures' of a field digest); the stored values of
Results.field stay those of the mid-height z cut. `run_pictures` makes the choice at the end of a run, while every plane
can still be read, and keeps the planes no snapshot holds (ResultsData.pictures); `shown_cuts` reads it back, live or
loaded."""
import re

import numpy as np

from ..core.constants import TENSOR_MESH
from ..io.results_io import FieldRecord
from ..model.field_data import PLANE_AXES, display_data
from ..model.session import live_snapshot_index
from ..model.study import stored_cut_planes
from ..viz.common import plane_text


def holds_values(field_data) -> bool:
    """Whether a cut has a finite value other than 0: a cut beside the field has only NaN, on cells also zeros."""
    values = np.asarray(field_data.values)
    return bool(np.any(np.isfinite(values) & (values != 0.0)))


def run_pictures(results, key, record, region) -> list:
    """The digest entry 'pictures' [{'plane': [axis, position [m]], 'outside': whether the cut misses the field (None:
    not
    known)}] of the 3D field `key` of a live run; planes that neither the stored field (record) nor the snapshot of the
    final state holds go into ResultsData.pictures. region: Session.field_range of the stored cut."""
    session, (physics, _, component) = results.session, key.partition('.')
    snapshot = state_snapshot(results)
    found, kept = [], []

    def add(plane, held=None):
        """The cut at plane (held: a snapshot has it), kept where nothing else holds it; its entry."""
        cut = held
        if held is None:
            cut = display_data(session.with_picture(session.stored_field(component, physics, plane)))
            if cut.plane == record.plane:
                cut = record
        entry = {'plane': [cut.plane[0], float(cut.plane[1])],
                 'outside': session.cut_outside(component, physics, cut.plane)}
        if entry['plane'] not in [other['plane'] for other in found]:
            found.append(entry)
            if held is None and cut is not record:
                kept.append(picture_record(session, cut))
        return entry, cut

    for index, plane in enumerate(stored_cut_planes(session.spec, session.parameters)):
        add(plane, None if snapshot is None or index >= len(snapshot.cuts) else snapshot.cuts[index].get(key))
    if all(entry['outside'] for entry in found):    # none stored, or all of them beside the field
        structure = next((plane for plane in results._default_cut_planes(key) if plane[0] == 'z'), None)
        planes = [structure or record.plane]
        if region is not None:
            planes.append(('z', region['abs_max_at'][2]))
        missed = list(found)
        for plane in planes:
            entry, cut = add(plane)
            if not entry['outside'] and holds_values(cut):
                break
        else:                                       # 0 all over the field: the first plane tells as much
            entry = found[len(missed)] if len(found) > len(missed) else found[0]
        found[:] = [*missed, *([] if entry in missed else [entry])]
    if kept:
        shown = [entry['plane'] for entry in found]
        results._data.pictures[key] = [cut for cut in kept if list(cut.plane) in shown]
    return found


def picture_record(session, cut) -> FieldRecord:
    """FieldRecord of a cut as it is shown."""
    cut, domain = cut.painted(), session.domain_of(cut.physics)
    if cut.x_centers is None or domain.grid_kind != TENSOR_MESH:   # pixels of one size
        x_min, x_max, y_min, y_max = cut.extent
        edges = [np.linspace(x_min, x_max, cut.values.shape[0] + 1), np.linspace(y_min, y_max, cut.values.shape[1] + 1)]
    else:                       # window cells
        window, all_edges = domain.physical_window(), domain.cell_edges()
        edges = [np.array(all_edges[axis][window[axis].start:window[axis].stop + 1])
                 for axis in ('xyz'.index(name) for name in PLANE_AXES[cut.plane[0]])]
    return FieldRecord(physics=cut.physics, component=cut.component, values=cut.values, x_edges=edges[0],
                       y_edges=edges[1], info=cut.info, time=cut.time, time_label=cut.time_label,
                       plane=(cut.plane[0], float(cut.plane[1])), mesh=cut.mesh)


def state_snapshot(results):
    """The Snapshot of the final state of a run, live or loaded (its cuts are those of the saved fields); None without
    one, and for parity sectors, whose snapshots hold the unfolded field."""
    snapshots = results._stored_snapshots()
    if not snapshots:
        return None
    index = live_snapshot_index(snapshots)
    snapshot = snapshots[-1 if index is None else index]
    return None if any(getattr(field_data, 'unfolded', False) for field_data in snapshot.fields.values()) else snapshot


def picture_entries(results, key):
    """run_pictures' choice for the 3D field `key`: the one in the summary, on a live run without one (a field no digest
    holds) made now; None for a run saved before it."""
    entries = (results._data.summary.get('fields') or {}).get(key, {}).get('pictures')
    if entries is None and results.is_live:
        physics, _, component = key.partition('.')
        record = results._data.fields.get(key)
        if record is None:
            record = picture_record(results.session, results.session.field(component, physics))
        entries = run_pictures(results, key, record, results.session.field_range(component, physics))
    return entries


def shown_cuts(results, key, entries=None) -> tuple:
    """([FieldData] of the cuts a figure or page of the 3D field `key` draws, [plane] of the stored cuts beside the
    field): the choice of picture_entries (entries: this one); for a run saved before it the stored cuts of the one
    snapshot with the values of the saved state, else the saved z cut."""
    record = results._data.fields.get(key)
    if entries is None:
        entries = picture_entries(results, key)
    if entries is None:
        saved = None if record is None else record.field_data()
        same = [snapshot for snapshot in results._stored_snapshots() if saved is not None and key in snapshot.fields
                and np.array_equal(snapshot.fields[key].values, saved.values, equal_nan=True)]
        # several alike (every mode, where the z cut is empty): which one is the saved state is not known
        cuts = [fields[key] for fields in same[0].cuts if key in fields] if len(same) == 1 else []
        cuts = [display_data(cut) for cut in cuts if holds_values(cut)]
        region = (results._data.summary.get('fields') or {}).get(key, {}).get('region') or {}
        if not cuts and saved is not None and region.get('cut_outside'):
            return [], [saved.plane]
        return cuts or ([] if saved is None else [saved]), []
    snapshot = state_snapshot(results)
    held = {} if snapshot is None else {tuple(fields[key].plane): fields[key] for fields in (snapshot.fields,
                                        *snapshot.cuts) if key in fields and fields[key].plane is not None}
    held.update({tuple(cut.plane): cut for cut in results._data.pictures.get(key, ())})
    shown, beside = [], []
    for entry in entries:
        plane = (entry['plane'][0], float(entry['plane'][1]))
        if entry['outside']:
            beside.append(plane)
        elif plane in held:
            cut = held[plane]
            shown.append(cut.field_data() if isinstance(cut, FieldRecord) else display_data(cut).painted())
        elif record is not None and tuple(record.plane) == plane:
            shown.append(record.field_data())
        elif results.is_live:
            physics, _, component = key.partition('.')
            shown.append(display_data(results.session.with_picture(results.field(component, physics, plane=plane))))
    return shown, beside


def picture_names(key, cuts) -> list:
    """Figure name of each cut of a field: the field's own name for the first, 'solid.u_abs_x_2.5um' for another."""
    names = [key]
    for cut in cuts[1:]:
        place = re.sub(r' = |(?<=[0-9]) ', lambda found: '_' if '=' in found[0] else '', plane_text(cut.plane))
        name = f'{key}_{place}'
        names.append(name if name not in names else f'{name}_{len(names) + 1}')
    return names


def beside_texts(results) -> list:
    """One text per plane that lies beside fields of a physics, so without a figure: a stored cut as a rule."""
    missed = {}
    for key, digest in (results._data.summary.get('fields') or {}).items():
        for entry in digest.get('pictures') or ():
            if entry['outside']:
                physics, _, component = key.partition('.')
                missed.setdefault((physics, *entry['plane']), []).append(component)
    return [f"no figures of {physics} on the cut {plane_text((axis, position))}: it lies beside the field "
            f"({', '.join(names[:4])}{f' and {len(names) - 4} more' if len(names) > 4 else ''})"
            for (physics, axis, position), names in missed.items()]
