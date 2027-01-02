"""Results: the outcome of run() (live: holds the GPU session until close()) or Results.load (a saved run directory):
fields, snapshots, feature / sweep / sector results, figures (one _figure_jobs), save and close. Web pages come from
its base ResultsPages (api.pages)."""
import copy
import functools
import itertools
import math
import shutil
import time
import warnings
import weakref
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..core import host_memory
from ..core.mirror import mirror_faces, unfold_faces, unfold_field
from ..core.renderer import primary_field_info
from ..core.solver_base import ResultNotSolved
from ..core.wavelengths import wavelength_label
from ..io.model_io import export_volume
from ..io.results_io import ResultsData, arrays_hint, load_results, save_results
from ..model.analytic import (CURVE_RESULT_KINDS, FFT_SERIES, RATIO_SERIES, band_rows, built_parameters,
                              complete_band_gaps, feature_curve, field_on_elements,
                              field_plane_height, is_segment_3d, line_curve, line_endpoints, line_plane,
                              snapshot_index, split_key, sweep_derived_xy, sweep_overlay_xy, sweep_quantities,
                              sweep_richardson, sweep_table_xy, table_xy)
from ..model.across_sweep import curve_plots, study_sweep_plots
from ..model.derived_units import derived_temperatures, derived_units
from ..model.field_data import CUTS_ARE_SAMPLED, finer_picture
from ..model.interface_sampling import interface_line_profile, line_curve_field_keys, projected_info
from ..model.kept_fields import KEPT_RUNS
from ..model.parameter_study import grid_plots, histogram_xy, table_rows
from ..io.run_status import read_run_status, run_status_lines
from ..model.reference_parameters import missing_parameters
from ..model.scene_3d import build_scene, object_cut_targets
from ..model.schema import get_registry
from ..model.session import (PICTURE_READ, VOLUME_MAX_BYTES, analysis_data, display_data, live_snapshot_index,
                             stored_line_profile)
from ..model.study import LogEvent, not_solved_text, parameter_set_spec, release_session
from ..model.study_sectors import ordered_sector_specs
from ..model.surrogate_study import surrogate_from_report
from ..viz.common import field_line, line_profile, plane_text
from ..viz.film_figure import film_pictures, save_film_figure
from ..viz.film_scene import FilmScene
from ..viz.result_plots import (VECTOR_STYLES, far_field_wavelengths, save_field_figure, save_line_profile_figure,
                                save_result_figure)
from .common import (_dft_intensity_stack, _dft_max_intensity, _error_text, _host_field_record, _log_line,
                     _save_scene_figure)
from .field_pictures import holds_values, picture_entries, picture_names, shown_cuts
from .pages import ResultsPages, flow_label, flow_plan, flow_vectors

_BUILD_SEQUENCE = itertools.count(1)   # build order of live Results (leak check on close)
_LIVE_RESULTS = weakref.WeakSet()      # Results whose GPU session is still open
_FLUX_FIGURE_SERIES = ('', 'power')    # flux_spectrum curve series drawn on its figure's power panel (as the GUI)
_DERIVED_SERIES_QUANTITY = 'derived_series:'   # Results.sweep_figure quantity prefix of a derived-series overlay
_PICTURE_ONLY = ('the run was saved by an older version, a snapshot of more than 1,000,000 cells, or unfolded parity '
                 'sectors. Run the model again, or read field(native=True) for the final state')
_OUTCOME_TEXT_LENGTH = 400              # characters of a run's message that an error of a reader repeats


def _scene_figure_jobs(results):
    """[('scene_3d', render(key, path))] of a 3D run: Results.scene_figure of the first saved field with a cut to show
    (objects only without one); [] in 2D."""
    if results.spec is None or results.spec.domain.size_z is None:
        return []
    field = next((key for key in results._data.fields if shown_cuts(results, key)[0]), None)
    return [('scene_3d', lambda key, path: results.scene_figure(path, field=field))]


def _stored_cut_index(snapshot, plane):
    """Index into snapshot.cuts of plane: an int (that stored cut) or (axis, position [m]) = the stored cut on that
    axis with the nearest cell-centre position; ValueError when the snapshot holds none there."""
    planes = [next(iter(fields.values())).plane if fields else None for fields in snapshot.cuts]
    stored_text = ', '.join(f'{plane_entry[0]} = {plane_entry[1]:.6g} m' for plane_entry in planes if plane_entry)
    if isinstance(plane, (int, np.integer)) and not isinstance(plane, bool):
        if not -len(planes) <= plane < len(planes):
            raise ValueError(f'stored cut {plane} out of range for {len(planes)} stored cuts ({stored_text or "none"})')
        return int(plane) % len(planes)
    if not (isinstance(plane, (tuple, list)) and len(plane) == 2 and plane[0] in ('x', 'y', 'z')):
        raise ValueError(f"plane must be (axis 'x' | 'y' | 'z', position in m) or a stored cut index, got {plane!r}")
    on_axis = [index for index, plane_entry in enumerate(planes) if plane_entry and plane_entry[0] == plane[0]]
    if not on_axis:
        raise ValueError(f"this snapshot stores no cut normal to {plane[0]!r} (study stored_cuts: "
                         f"{stored_text or 'none'}; the default cut is plane=None)")
    return min(on_axis, key=lambda index: abs(planes[index][1] - float(plane[1])))


@dataclass(frozen=True, eq=False)
class _SnapshotRecord:
    """A snapshot's FieldData in the place of a saved FieldRecord (_case_results)."""
    data: object

    def field_data(self):
        return self.data.painted()

    @property
    def keeps_cells(self):
        return self.data.keeps_cells

    def native_cells(self):
        return self.data.native_cells()


@dataclass
class _CurveProfile:
    """Field profile along a line curve: containing-cell samples (element meshes: the solution at the sample points) at
    distance [m] from start, the sampled cell centres or points (x, y; a 3D segment also z), FieldInfo, height = the z
    of a 2D line's 3D cut (None otherwise), figure title, note = why it is not the solution itself ('' = it is)."""
    start: tuple
    end: tuple
    distance: np.ndarray
    samples: np.ndarray
    centres: tuple
    info: object
    height: float | None
    title: str
    note: str = ''


class TableRows(list):
    """The rows of a result table, a list with one dict {column: value} per row; units: {column: unit}."""

    def __init__(self, rows, units):
        super().__init__(rows)
        self.units = units


def _table_records(key, result) -> TableRows:
    """TableRows of a table result; ValueError, naming what to read, for a result that is no table."""
    kind = result.get('kind')
    if 'columns' in result and 'rows' in result:
        columns = result['columns']
        if len(set(columns)) < len(columns):   # a dict would drop one of them
            raise ValueError(f"{key!r} has two columns of one name: read result({key!r})['columns'] and ['rows']")
        units = result.get('units') or [''] * len(columns)
        return TableRows((dict(zip(columns, row, strict=True)) for row in result['rows']),
                         dict(zip(columns, units, strict=True)))
    if 'table' in result and 'columns' in result['table']:   # a curve with the table of its last solve
        return _table_records(key, result['table'])
    if 'series' in result:
        raise ValueError(f"{key!r} is a curve (kind {kind}), it has no rows: read result({key!r})['x'] and "
                         f"['series'][NAME], NAME one of {', '.join(map(str, result['series']))}")
    raise ValueError(f"{key!r} is a {kind} result, it has no rows: result({key!r}) has {', '.join(result)}")


class _ReadMethod:
    """A method of Results without arguments that people also try as a property: results.summary['derived'] says what to
    write."""

    def __init__(self, function):
        self._function = function
        functools.update_wrapper(self, function)

    def __get__(self, instance, owner=None):
        return self if instance is None else _BoundRead(self._function, instance)

    def __call__(self, instance):
        return self._function(instance)


class _BoundRead:
    """results.summary before its (): callable, and a clear error for anything else."""

    def __init__(self, function, instance):
        self._function, self._instance = function, instance
        functools.update_wrapper(self, function)

    def __call__(self):
        return self._function(self._instance)

    def _refuse(self, text):
        name = self._function.__name__
        raise TypeError(f'Results.{name} is a method: write results.{name}(){text}')

    def __getitem__(self, key):
        self._refuse(f'[{key!r}]')

    def __iter__(self):
        self._refuse('')

    def __len__(self):
        self._refuse('')

    def __contains__(self, item):
        self._refuse('')

    def __bool__(self):
        return True   # as every method


class _PropertyList(list):
    """A list read from a property: results.warnings() says what to write."""

    def __call__(self):
        raise TypeError('Results.warnings is a property, a list of texts: write results.warnings without ()')


# names looked for on Results -> where they are (Results.__getattr__)
_ELSEWHERE = {
    'derived': "results.summary()['derived'] {name: value at the end of the run}; along the run "
               "results.summary()['derived_series']",
    'derived_series': "results.summary()['derived_series'] {x, series {name: [value per output time or wavelength]}}",
    'derived_extremes': "results.summary()['derived_extremes'] {name: {value, time, position}}",
    'errors': "results.summary()['errors']",
    'fields': 'results.field_names() and results.field(name)',
    'results': 'results.result_names() and results.result(key)',
}
_ELSEWHERE['derived_values'] = _ELSEWHERE['derived']


class Results(ResultsPages):
    """Outcome of run() (live: holds the GPU session until close()) or Results.load (CPU only): status, summary(),
    fields, feature results, figures, web pages (export_html: ResultsPages) and save. Live calls use the GPU on the
    calling thread."""

    def __init__(self, status, spec, out_dir, session, build_summary, log, data=None, log_start=None):
        self.status = status
        self.spec = spec                    # the user's coerced spec (model.json), None when it was invalid
        self.out_dir = out_dir
        self.session = session
        self.build_summary = build_summary
        self.log = log                      # list of str, the lines of log.txt; close-time warnings are appended
        self._data = data if data is not None else ResultsData(
            summary={}, fields={}, results={}, sweep_results=[], snapshots=[], log_lines=[], spec=spec,
            figure_files=[])                # host cache: what save() writes and a closed Results serves
        self._log_start = time.perf_counter() if log_start is None else log_start
        self._left_out = {}                 # result key -> why the run summary has no such result (reason text)
        self._told_unfinished = False       # _check_solved has warned
        self._cut_targets = None            # scene_3d.object_cut_targets of the built model
        self._one_case_text = ''            # of _case_results, fields without feature results: what a read of one says
        self.build_sequence = None
        if session is not None:
            self.build_sequence = next(_BUILD_SEQUENCE)
            _LIVE_RESULTS.add(self)

    @staticmethod
    def load(path) -> 'Results':
        """CPU-only Results of a saved run directory (FileNotFoundError without summary.json). A RuntimeWarning if
        a later run in that directory is still under way or ended without a report: these are the earlier results."""
        directory = Path(path)
        data = load_results(directory)
        run_status = read_run_status(directory)
        if run_status is not None:
            warnings.warn(f"{directory}: {'; '.join(run_status_lines(run_status, log=False))}", RuntimeWarning,
                          stacklevel=2)
        return Results(data.summary.get('status', 'unknown'), data.spec, directory, None, None,
                       list(data.log_lines), data=data)

    @property
    def is_live(self) -> bool:
        """True while the GPU session is open."""
        return self.session is not None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback):
        self.close()
        return False

    def __getattr__(self, name):   # reached only by a name that Results does not have
        where = _ELSEWHERE.get(name)
        raise AttributeError(f"Results has no {name!r}"
                             + ('' if where is None else f': read {where}')
                             + ('' if name.startswith('_') else
                                ' (every name: python -m open_sol describe results.python_api)'), name=name, obj=self)

    @_ReadMethod
    def summary(self) -> dict:
        """Deep copy of the summary.json content (JSON-able after results_io.json_safe): of a curve only its min / max,
        its arrays are in result(). 'warnings' and 'errors' are lists of texts; `log` has the lines of log.txt."""
        return copy.deepcopy(self._data.summary)

    @property
    def warnings(self) -> list:
        """Texts of the warnings of the run, a copy of summary()['warnings'] (also closed or loaded)."""
        texts = self._data.summary.get('warnings')
        if texts is None:   # the short report of a run that broke off has none: its log does
            texts = [line.split('[warning] ', 1)[1] for line in self.log if '[warning] ' in line]
        return _PropertyList(texts)

    @_ReadMethod
    def field_names(self) -> list:
        """'physics.component' keys: every output field while live, else the saved ones."""
        if self.is_live:
            return [f'{physics}.{info.name}' for physics, info in self.session.available_fields()]
        return list(self._data.fields)

    @_ReadMethod
    def result_names(self) -> list:
        """'physics.feature' keys that result() gives: while live every built result feature but those the run summary
        left out (not solved for by this study, or failed: a log line each), else the saved ones."""
        return list(self._result_kinds())

    def arrays_hint(self):
        """One line on how to read the arrays of the saved run (summary() has only min / max of a curve), None when it
        has none or did not save them."""
        saved = self.out_dir is not None and (self._data.summary.get('files') or {}).get('arrays')
        return arrays_hint(self._data, Path(self.out_dir).as_posix()) if saved else None

    def field(self, name, physics=None, plane=None, unfold=False, native=False, samples=None):
        """FieldData on the native window cells (values float32 (nx, ny), x_centers / y_centers float64); name is
        'physics.component' or a component unique among field_names() (or narrowed by physics). 3D models: plane
        (axis 'x' | 'y' | 'z', position [m]) picks the cut (live Results only; saved fields are the mid-height z
        cut). Triangle meshes, native or not, live or saved: values is an image over the window, NaN outside the
        mesh. The numbers per element are in .elements (None in older saves): values (m,), centroids (m, 2) [m] and
        areas (m,) [m^2] of the elements that hold the field, with integrate(w) and mean(w) of a weight w(x, y):
            results.field('heat.T').elements.mean(lambda x, y: np.exp(-(x**2 + y**2) / w0**2))
        (the same at every output time: a derived value, e.g. T*exp(-(x**2 + y**2)/w0**2) with operation integral, in
        summary()['derived_series']). The numbers at the nodes are in triangulation (None for a field constant per
        element):
            nodes, triangles, node_values = results.field('heat.T').triangulation   # (n, 2) m, (k, 3), (n,)
        with the edge midpoints among the nodes at quadratic order; both of the drawn part also with unfold. These
        triangles cover the whole mesh, walls and holes of the physics too: integrate or average only those of
        .active_triangles (bool (k,), True where the field is; None: not known, as in older saves). A node on a
        material outline has the mean of both sides where the field jumps: derived values and values keep them apart.
        Tetrahedra: samples on the cut plane only, 96 along the longest window side, or `samples` of them (live Results
        only; study cut_samples stores such pictures: snapshot_field(...).display). unfold: the field mirrored over the
        model's x / y mirror faces and the rotation axis of an axisymmetric field (core.mirror.unfold_faces /
        unfold_field; ValueError for a field without a parity; a parity-sector run: the last sector's signs, whose
        state this is). Polar / spherical domains: a containing-cell image over the sector's box, or with native the
        (r, angle) window cells (axes ('r', 'phi' |
        'theta'), y_centers in rad, mapped_centres the drawing-plane x / y); native changes nothing on other grids."""
        matches = self._field_matches(name, physics)
        if len(matches) != 1:
            raise self._field_lookup_error(name, physics, matches)
        key = matches[0]
        field_physics, _, component = key.partition('.')
        self._check_solved(field_physics)
        if samples is not None:
            if not self.is_live:
                raise ValueError(f'samples={samples} needs live Results: {CUTS_ARE_SAMPLED}')
            field_data = self.session.sampled_cut(component, physics=field_physics, plane=plane, samples=samples)
        elif self.is_live:
            field_data = self.session.field(component, physics=field_physics, plane=plane, native=native)
        elif plane is not None:
            raise ValueError('plane= needs live Results (saved fields are the mid-height z cut; the study '
                             "stored_cuts planes are in the snapshots: snapshot_field(-1, name, plane=...))")
        elif native:
            field_data = self._native(self._data.fields[key], key)
        else:
            field_data = self._data.fields[key].field_data()
        self._tell_real_part(key, field_data.values, None if self.is_live else self._data.fields)
        if not unfold:
            return field_data
        if self.spec is None:
            raise ValueError('unfold=True needs the model spec of the run (missing from this run directory)')
        return unfold_field(field_data, unfold_faces(self._state_spec(), field_physics))

    def _native(self, stored, key):
        """The native=True form of a stored FieldData or FieldRecord; ValueError for a polar / spherical field of which
        only a picture is stored."""
        if (not stored.keeps_cells and self.spec is not None and self.spec.domain.coordinates != 'cartesian'
                and self.spec.dimensions != 1):   # 1D fields are their cells either way
            raise ValueError(f"field '{key}' is stored as a picture over the sector's box, without its (r, angle) "
                             f'cells: {_PICTURE_ONLY}')
        return stored.native_cells()

    def _state_spec(self):
        """The spec whose mirror signs the live / saved state has: a parity-sector run's last sector, else self.spec."""
        sectors = self._data.summary.get('parity_sectors')
        if not sectors or not sectors.get('labels'):
            return self.spec
        return dict(ordered_sector_specs(self.spec))[sectors['labels'][-1]]

    def rows(self, physics, feature=None, **options) -> list:
        """A table result (names and options as for result()) as a list with one dict {column: value} per row; its
        .units is {column: unit}. rows('parameter_study'): the runs of a parameter study. ValueError, naming what to
        read, for a result that is no table."""
        if (physics, feature) == ('parameter_study', None):
            columns, rows = table_rows(self.parameter_study())
            return _table_records(physics, {'columns': columns, 'rows': rows})
        return _table_records('.'.join(_result_key_parts(physics, feature)),
                              self.result(physics, feature, **options))

    def sweep_rows(self, physics, feature=None) -> list:
        """rows() of every sweep value in one list: each dict starts with the swept parameter {parameter: value}; a
        failed value has no rows."""
        key, sweep = '.'.join(_result_key_parts(physics, feature)), self._sweep_summary()
        parameter, found = sweep['parameter'], TableRows([], {})
        for value, result in zip(sweep['values'], self.sweep_result(physics, feature)):
            if result is None:
                continue
            records = _table_records(key, result)
            if parameter in records.units:
                raise ValueError(f"{key!r} has a column with the name of the swept parameter {parameter!r}: read "
                                 f'sweep_result({key!r})')
            found.extend({parameter: value, **record} for record in records)
            found.units = {parameter: '', **records.units}
        return found

    def result(self, physics, feature=None, **options) -> dict:
        """Feature result dict of (physics, feature) or one 'physics.feature' key (names in the model), arrays
        included: a table is easier read as rows(key), a dict per row; a curve is result('em.through')['series'][NAME]
        over ['x'], describe <type>.<feature> has the keys.
        Live: Session.feature_result(**options); otherwise the saved dict, where only freq_index (dft_fields) is
        accepted (adds freq_index + intensity like the live call). ResultNotSolved (live) / KeyError for a result the
        run does not have; of a run that did not complete they name its first error."""
        physics, feature = _result_key_parts(physics, feature)
        self._check_solved(physics)
        if self.is_live:
            try:
                return self.session.feature_result(physics, feature, **options)
            except (RuntimeError, ValueError) as exc:   # 'needs a solve first' alone hides why there was none
                if not self._outcome_text() or type(exc) not in (ResultNotSolved, RuntimeError, ValueError):
                    raise
                raise type(exc)(f'{exc}{self._outcome_text()}') from exc
        key = f'{physics}.{feature}'
        stored = self._data.results.get(key)
        if stored is None:
            if self._one_case_text:
                raise KeyError(self._one_case_text.format(key=key))
            swept = any(key in value_results for value_results in self._data.sweep_results)
            raise KeyError(f"no saved result {key!r}{self._left_out_text(key)}{self._outcome_text()}; saved: "
                           f"{', '.join(self._data.results) or 'none'}"
                           + (f'; per sweep value: sweep_result({key!r})' if swept else ''))
        freq_index = options.pop('freq_index', None)
        if options:
            raise ValueError(f'result options {sorted(options)} need a live session; a closed or loaded Results '
                             f'only takes freq_index (dft_fields)')
        result = {name: copy.deepcopy(value) for name, value in stored.items() if name != 'intensity_all'}
        if freq_index is None:
            return result
        if stored.get('kind') != 'dft_fields':
            raise ValueError(f"freq_index applies to dft_fields results; {key!r} is a {stored.get('kind')} result")
        intensity_all = stored.get('intensity_all')
        if intensity_all is None:
            raise ValueError(f'{key!r} has no saved DFT intensities (saved without arrays)')
        if isinstance(freq_index, bool) or not isinstance(freq_index, (int, np.integer)):
            raise TypeError(f'freq_index must be an int, got {freq_index!r}')
        if not 0 <= int(freq_index) < intensity_all.shape[0]:
            raise IndexError(f'freq_index {freq_index} out of range for {intensity_all.shape[0]} DFT frequencies')
        result['freq_index'] = int(freq_index)
        result['intensity'] = np.array(intensity_all[int(freq_index)], dtype=np.float64)
        return result

    def sparameters(self, physics, feature=None):
        """core.sparameters.SParameters of an S-parameter result (live or saved): an 'sparameters' feature (mode-port
        EM types, em_eme / em_eme_3d) or an em_fdfd_3d 'touchstone' feature; ValueError for any other result. The
        complete matrix comes from the port_sweep study (em_fdtd_3d, em_fdtd_ez / _hz) or a frequency_domain study of
        em_fdfd_ez / _hz whose feature names no source_port; other mode-port runs measure one column (join them with
        core.sparameters.merge_columns)."""
        from ..core.sparameters import has_sparameters, sparameters_from_result
        result = self.result(physics, feature)
        if not has_sparameters(result):
            raise ValueError(f'{_result_key_parts(physics, feature)}: not an S-parameter result (use an sparameters '
                             'feature, or touchstone of em_fdfd_3d)')
        return sparameters_from_result(result)

    def network(self, physics, feature=None) -> dict:
        """S-parameter sweep of an S-parameter result (live or saved; sparameters()): {'frequency' (f,) [Hz], 's' (f,
        n, n) complex (NaN in unmeasured columns), 'references' (n,) [ohm] (nominal 50 ohm for power-normalised
        optical data), 'labels' (n,), 'normalization', 'port_modes', 'reference_planes', 'measured_ports'} and, for a
        touchstone feature of em_fdfd_3d, 'z' [ohm] / 'y' [S] (f, n, n) complex; ValueError for a result without
        them. viz.network_figures draws it."""
        network = self.sparameters(physics, feature)
        result = self.result(physics, feature)
        data = {'frequency': network.frequency.copy(), 's': np.array(network.s),
                'references': network.touchstone_references(), 'labels': list(network.ports),
                'normalization': network.normalization, 'port_modes': list(network.modes),
                'reference_planes': list(network.reference_planes), 'measured_ports': list(network.measured)}
        if all(name in result for name in ('z_re', 'z_im', 'y_re', 'y_im')):
            data['z'] = np.asarray(result['z_re']) + 1j * np.asarray(result['z_im'])
            data['y'] = np.asarray(result['y_re']) + 1j * np.asarray(result['y_im'])
        return data

    @_ReadMethod
    def snapshots(self) -> list:
        """[(time [s], label, ['physics.component' keys])] of the stored snapshots, live, closed or loaded alike
        (frequency_domain: one per wavelength, label 'lambda = <nm> nm'; time snapshots: label None); 3D stored cut
        planes: summary()['stored_cuts']."""
        return [(snapshot.time, snapshot.label, list(snapshot.fields)) for snapshot in self._stored_snapshots()]

    def snapshot_field(self, index, name, physics=None, plane=None, native=False):
        """FieldData of snapshot index (as in snapshots(); negative counts from the end), name as in field(): native
        window cells with x_centers / y_centers up to 250,000 cells, else the cell under each pixel centre (x_centers
        None, reduction 'nearest'; FieldData.display: the peak-per-pixel image the GUI shows, display paths only;
        tetrahedra with the study setting cut_samples: display.values are the finer samples of the same plane).
        Triangle meshes: an image, with the numbers in .elements and .triangulation as in field().
        3D: plane None = the mid-height z cut, (axis, position [m]) = the study stored_cuts plane on that axis nearest
        position (FieldData.plane says where), an int = that stored cut. native as in field(): the (r, angle) cells of a
        polar / spherical domain, of every stored mode and time."""
        stored = self._stored_snapshots()
        if not -len(stored) <= index < len(stored):
            raise IndexError(f'snapshot index {index} out of range for {len(stored)} snapshots{self._outcome_text()}')
        return self._snapshot_entry_field(stored[index], name, physics, plane, native)

    def _snapshot_entry_field(self, snapshot, name, physics, plane, native=False):
        """FieldData of name in one Snapshot (plane, native: as snapshot_field)."""
        snapshot_fields = snapshot.fields if plane is None else snapshot.cuts[_stored_cut_index(snapshot, plane)]
        matches = self._field_matches(name, physics, list(snapshot_fields))
        if len(matches) != 1:
            raise self._field_lookup_error(name, physics, matches, list(snapshot_fields))
        field_data = snapshot_fields[matches[0]]
        self._tell_real_part(matches[0], field_data.values, snapshot_fields)
        return self._native(field_data, matches[0]) if native else field_data.painted()

    def volume(self, name, physics=None, max_bytes=VOLUME_MAX_BYTES):
        """session.VolumeData (values float32 (wx, wy, wz), x / y / z cell centres) of a 3D field on the window cells,
        name as in field(); live Results only, ValueError above max_bytes of host values (default 1 GiB)."""
        if not self.is_live:
            raise ValueError('volume() needs live Results (run directories hold cut planes only)'
                             + self._outcome_text())
        matches = self._field_matches(name, physics)
        if len(matches) != 1:
            raise self._field_lookup_error(name, physics, matches)
        field_physics, _, component = matches[0].partition('.')
        self._check_solved(field_physics)
        return self.session.volume(component, physics=field_physics, max_bytes=max_bytes)

    def export_volume(self, name, path, physics=None, max_bytes=VOLUME_MAX_BYTES) -> Path:
        """Write volume(name, physics, max_bytes) as .npz (io.export_volume: values, x / y / z centres, metadata);
        returns the path."""
        path = Path(path)
        export_volume(self.volume(name, physics=physics, max_bytes=max_bytes), path)
        return path

    def sweep_result(self, physics, feature=None) -> list:
        """Result dict of (physics, feature) or 'physics.feature' per sweep value (summary()['sweep']['values']
        order; None for a failed value), live, closed or loaded alike: the tables and curves of every value (tables
        as dicts: sweep_rows; its fields: sweep_field, sweep_value_results)."""
        physics, feature = _result_key_parts(physics, feature)
        key = f'{physics}.{feature}'
        sweep_results = self._data.sweep_results
        if not any(key in value_results for value_results in sweep_results):
            saved = sorted({name for value_results in sweep_results for name in value_results})
            raise KeyError(f"no sweep result {key!r}; sweep results: {', '.join(saved) or 'none (no sweep)'}"
                           + self._outcome_text())
        return [copy.deepcopy(value_results[key]) if key in value_results else None
                for value_results in sweep_results]

    def sweep_xy(self, physics, feature=None, column='frequency', sort=True) -> dict:
        """'xy' result of a per-sweep-value 'table' result vs the swept parameter (analytic.sweep_table_xy): series
        '<column>_<k>' = the k-th smallest (sort) or k-th row value, e.g. the bands of a resonance_monitor k sweep;
        sort, and tables with a column band (a solid's Bloch cells): k is that number."""
        sweep = self._sweep_summary()
        return sweep_table_xy(sweep['parameter'], sweep['values'], self.sweep_result(physics, feature), column, sort)

    def sweep_gaps(self, physics, feature=None) -> list:
        """Complete band gaps of a sweep over a Bloch wavenumber (analytic.complete_band_gaps) from a table with band
        numbers: [{below_band, from, to, relative_width}], within the swept values solved."""
        results = self.sweep_result(physics, feature)
        if band_rows(results) is None or any('rigid_modes' not in table for table in results if table is not None):
            raise ValueError(f"{'.'.join(_result_key_parts(physics, feature))}: not every table of the sweep numbers "
                             "its bands (column band in the resonance_table of a lossless solid with a periodic cell "
                             "or an axial wavenumber)")
        return complete_band_gaps(results)

    def sweep_richardson(self, name) -> dict:
        """Richardson fit (analytic.richardson_fit: extrapolated, order, coefficient, error estimates) of derived value
        name vs the swept parameter (a step size or cell count > 0)."""
        sweep = self._sweep_summary()
        return sweep_richardson(sweep['parameter'], sweep['values'], sweep['derived'] or {}, name)

    @_ReadMethod
    def sweep(self) -> dict:
        """Copy of the summary's sweep table: parameter, values, derived (+ reference / error), converged, failed and
        derived_series per value (+ continued: true of a sweep with continue_previous; peak: the record of a peak search,
        SweepSpec.peak_value); KeyError without a sweep."""
        sweep = self._sweep_summary()
        keys = ('parameter', 'values', 'derived', 'reference', 'error', 'converged', 'failed', 'derived_series',
                *(key for key in ('continued', 'peak') if key in sweep))
        return copy.deepcopy({key: sweep.get(key) for key in keys})

    def across_sweep(self) -> dict:
        """Copy of the summary's record of the derived values with the source 'sweep': parameter, derived {name: number},
        reference, error, left_out [{index, value, reason}] (the points that failed or did not converge); KeyError
        without one. In a parameter study: its table, and rows('parameter_study')."""
        record = self._data.summary.get('across_sweep')
        if not record:
            raise KeyError("the run has no derived value with the source 'sweep' over a parameter sweep"
                           + self._outcome_text())
        return copy.deepcopy(record)

    def convergence(self) -> dict:
        """Copy of the mesh refinement report of a StudySpec.adaptation run (convergence.json: target, levels, Richardson
        estimate, converged, stop_reason, adapted meshes); KeyError without one."""
        report = self._data.summary.get('convergence')
        if not report:
            raise KeyError(f'the run has no mesh refinement levels (StudySpec.adaptation){self._outcome_text()}')
        return copy.deepcopy(report)

    def parameter_study(self) -> dict:
        """Copy of the report of a StudySpec.parameter_study run (describe('results'): table of the runs, statistics,
        yield, sensitivity); KeyError without one."""
        return copy.deepcopy(self._study_summary())

    def _study_summary(self):
        report = self._data.summary.get('parameter_study')
        if not report:
            raise KeyError(f'the run has no parameter study (StudySpec.parameter_study){self._outcome_text()}')
        return report

    def surrogate(self, results=None, **options):
        """model.surrogate_study.Surrogate fitted to the runs of a parameter study: a fast approximate model of its
        derived values (results: names, None = all) with its uncertainty, for .predict, .quality, .yield_estimate,
        .sensitivity and .optimum; the distributions, correlations and limits of the study are taken over. options:
        those of model.surrogate_study.fit_surrogate (kernel, trend, noise, log, ...). KeyError without such a study,
        ValueError when its runs do not determine a fit; a poor fit warns."""
        return surrogate_from_report(self.parameter_study(), results, **options)

    def sweep_field(self, index, name, snapshot=-1, physics=None, plane=None, native=False):
        """FieldData of a kept snapshot (SweepSpec.keep_fields) of sweep value index (summary()['sweep']['values']
        order); snapshot, name, physics, plane and native as in snapshot_field; live, closed or loaded alike."""
        return self._kept_field(*self._kept_sweep_value(index), snapshot, name, physics, plane, native)

    def sweep_value_results(self, index) -> 'Results':
        """CPU-only Results of sweep value index from its kept snapshots (SweepSpec.keep_fields): its stored fields and
        snapshots with the model at that value; no feature results: those are in sweep_result(key)[index] of this
        Results."""
        if index < 0:
            raise IndexError(f'sweep value index {index}: count from 0')
        snapshots, case = self._kept_sweep_value(index)
        sweep = self._sweep_summary()
        return self._case_results(snapshots, case, {sweep['parameter']: sweep['values'][index]},
                                  'the Results of one sweep value holds fields only: take {key!r} of that value from '
                                  'the Results of the whole run, sweep_result({key!r})[index]')

    def run_index(self, run) -> int:
        """Row (0-based) in the table of a parameter study of the run with the name `run` (its label: a corner's name,
        'nominal', 'sample 3', ...; ValueError with the names for an unknown one or one that several runs have), or
        `run` itself as a number."""
        labels = self._study_summary()['table']['label']
        if isinstance(run, int) and not isinstance(run, bool):
            if not -len(labels) <= run < len(labels):
                raise IndexError(f'run {run} out of range for the {len(labels)} runs of the parameter study')
            return run % len(labels)
        found = [index for index, label in enumerate(labels) if label == run]
        if len(found) != 1:
            names = ', '.join(map(repr, labels[:20])) + (f' and {len(labels) - 20} more' if len(labels) > 20 else '')
            raise ValueError(f'{len(found)} runs are named {run!r}: give the number of one, {found}' if found else
                             f'no run is named {run!r}; the runs of this parameter study: {names}')
        return found[0]

    def run_field(self, run, name, snapshot=-1, physics=None, plane=None, native=False):
        """FieldData of a kept snapshot (ParameterStudySpec.keep_fields) of a run of a parameter study, by its name or
        number (run_index); snapshot, name, physics, plane and native as in snapshot_field; live, closed or loaded
        alike."""
        return self._kept_field(*self._kept_run(self.run_index(run)), snapshot, name, physics, plane, native)

    def run_results(self, run) -> 'Results':
        """CPU-only Results of one run of a parameter study, by its name or number (run_index), from its kept snapshots
        (ParameterStudySpec.keep_fields): its stored fields and snapshots with the model at its parameter values, for
        field, figure and export_html; no feature results, which are kept of the last run only. Its derived values are
        in rows('parameter_study')."""
        index = self.run_index(run)
        snapshots, case = self._kept_run(index)
        values = {name: column[index] for name, column in self._study_summary()['table']['parameters'].items()}
        return self._case_results(snapshots, case, values,
                                  'the Results of one run of a parameter study holds fields only: {key!r} is kept of '
                                  'the last run, in the Results of the whole study')

    def _kept_sweep_value(self, index) -> tuple:
        """(kept snapshots, name of the case in a message) of a sweep value."""
        kept = self._data.case_snapshots
        if not kept or not self._data.summary.get('sweep'):
            raise KeyError('no kept sweep snapshots: run the sweep with keep_fields true')
        if not -len(kept) <= index < len(kept):
            raise IndexError(f'sweep value index {index} out of range for {len(kept)} sweep values')
        return kept[index], f'sweep value {index}'

    def _kept_run(self, index) -> tuple:
        """(kept snapshots, name of the case in a message) of a run of a parameter study."""
        study, kept = self._study_summary(), self._data.case_snapshots
        if not kept:
            raise KeyError('no kept fields of the runs: run the parameter study with keep_fields true')
        table = study['table']
        case = f"run {table['label'][index]!r}"
        if not kept[index]:
            held = ', '.join(repr(table['label'][other]) for other in study['kept_fields'][:20])
            raise ValueError(f'{case} kept no fields ('
                             + ('it failed' if table['status'][index] == 'failed' else
                                f"of more than {KEPT_RUNS} runs only evenly chosen ones do, or none were stored")
                             + f"); they are kept of {held or 'no run'}{' ...' * (len(study['kept_fields']) > 20)}")
        return kept[index], case

    def _kept_field(self, snapshots, case, snapshot, name, physics, plane, native):
        if not -len(snapshots) <= snapshot < len(snapshots):
            raise IndexError(f'snapshot {snapshot} out of range for the {len(snapshots)} kept snapshots of {case}'
                             + self._outcome_text())
        return self._snapshot_entry_field(snapshots[snapshot], name, physics, plane, native)

    def _case_results(self, snapshots, case, values, results_text) -> 'Results':
        """Results of one case of a sweep or parameter study, at the parameters {name: value}; results_text: what a
        read of a feature result says."""
        if not snapshots:
            raise ValueError(f'{case} kept no snapshots (it failed, or none were stored){self._outcome_text()}')
        if self.spec is None:
            raise ValueError(f'{case} needs the model spec of the run (missing from this run directory)')
        state = next((snapshot for snapshot in reversed(snapshots) if snapshot.live), snapshots[-1])
        case_spec = parameter_set_spec(self.spec, values)
        data = ResultsData(summary={}, fields={key: _SnapshotRecord(field_data)
                                               for key, field_data in state.fields.items()},
                           snapshots=list(snapshots), spec=case_spec)
        case_results = Results(self.status, case_spec, None, None, None, list(self.log), data=data)   # log: warnings
        case_results._one_case_text = results_text
        return case_results

    def sweep_figure(self, quantity, path, series=None, title='') -> str:
        """PNG of a sweep: quantity 'physics.feature' = that result per swept value, one curve each
        (analytic.sweep_overlay_xy; series picks an xy / flux_spectrum series), 'derived' = every derived value vs the
        swept parameter, 'derived_series:<name>' = that derived value along the study axis per swept value."""
        sweep = self._sweep_summary()
        parameter, values = sweep['parameter'], sweep['values']
        if quantity == 'derived':
            xy = (self._derived_by_unit(sweep_derived_xy(parameter, values, sweep['derived'],
                                                         in_order=bool(sweep.get('continued'))))
                  if sweep['derived'] else None)
            heading = f'Derived values vs {parameter}'
        elif quantity.startswith(_DERIVED_SERIES_QUANTITY):
            name = quantity[len(_DERIVED_SERIES_QUANTITY):]
            xy, _value_indices = sweep_overlay_xy(parameter, values, sweep.get('derived_series') or [], name)
            if xy is not None:
                unit = derived_units(self.spec, self._data.summary).get(name, '')
                xy = {**xy, 'series_units': dict.fromkeys(xy['series'], unit)}
            heading = f'{name} along the study, per {parameter}'
        else:
            xy, _value_indices = sweep_overlay_xy(parameter, values, self.sweep_result(quantity), series or '')
            heading = f"{quantity}{f' {series}' if series else ''} per {parameter}"
        if xy is None:
            raise ValueError(f"no sweep value has a curve of {quantity!r}{f' series {series!r}' if series else ''}"
                             + self._outcome_text())
        return save_result_figure(xy, path, title=title or heading)

    def _derived_by_unit(self, xy) -> dict:
        """An xy of derived values with their units, for a figure with a panel per unit: of unknown unit each apart, and
        the absolute temperatures apart from rises, both in K."""
        units = derived_units(self.spec, self._data.summary)
        temperatures = derived_temperatures(self.spec, self._data.summary)
        differences = any(units.get(name) == 'K' and name not in temperatures for name in xy['series'])
        return dict(xy, series_units={name: units.get(name, '') for name in xy['series']},
                    series_apart=[name for name in xy['series'] if name not in units
                                  or differences and name in temperatures])

    def _sweep_summary(self):
        sweep = self._data.summary.get('sweep')
        if not sweep:
            raise KeyError(f'the run has no parameter sweep{self._outcome_text()}')
        return sweep

    def _figure_jobs(self, series=None, vectors=None):
        """[(figure stem, render(path))] of every figure of a run (api.run figures=True, CLI show --figures): saved
        fields and feature results (a helium film: one per picture, which stand for the fields of a film on an
        outline or 3D faces and for the vortex energy where there are traps), derived_series, the sweep overlays,
        spread_<derived value> per histogram of a parameter study, study_<derived value or curve>_vs_<parameter> of a
        grid and of the sweeps in the runs of a study, derived_<plot> per derived curve plot,
        <key>_vs_<x> per table curve, curve_<name> per line curve, a 3D run's scene_3d; series (CLI --series): only
        that series of the xy results and sweep overlays that have it; vectors (CLI --vectors): 'streamlines' /
        'arrows' over every field figure with an in-plane vector (api.pages.flow_plan), the others plain."""
        data = self._data
        available = set(data.fields)
        field_vectors = {key: vectors if vectors is not None
                         and flow_plan(self.spec, key, available, any_type=True) is not None
                         and field_line(data.fields[key].field_data()) is None else None
                         for key in data.fields}
        curves = [] if self.spec is None else self.spec.analytic_curves
        films = {key.partition('.')[0]: FilmScene.from_arrays(result['scene']) for key, result in data.results.items()
                 if result.get('kind') == 'film_view'}
        replaced = {key for key in data.fields if (film := films.get(key.partition('.')[0])) is not None and (
            film.kind in ('outline', 'surface')                                     # its cells give no picture
            or film.traps and key.endswith('.vortex_energy'))}                      # film_view_traps has its colours
        line_curves = [curve for curve in curves if curve.target == 'line'
                       and (self.session is not None or curve.snapshot is not None)]
        table_plots = list(dict.fromkeys(   # (result key, x column) of the curves on a table result, in curve order
            (curve.target, curve.x_column) for curve in curves
            if (data.results.get(curve.target) or {}).get('kind') == 'table'))
        derived_plots = [(plot, xy) for plot, xy, _errors in self.derived_curves() if xy is not None]
        derived_series = data.summary.get('derived_series') and self._derived_by_unit(data.summary['derived_series'])
        xy_with_series = {key for key, result in data.results.items()
                          if series and result.get('kind') == 'xy' and series in result.get('series', {})}
        return ([(name, lambda path, key=key, cut=cut: self._field_figure(key, path, vectors=field_vectors[key],
                                                                           cut=cut))
                 for key in data.fields if key not in replaced for name, cut in self._field_pictures(key)]
                + [(key, lambda path, key=key: self._result_figure(
                    key, path, series=series if key in xy_with_series else None))
                   for key, result in data.results.items() if result.get('kind') != 'film_view']
                + [(stem, lambda path, key=key, picture=picture: self._film_figure(key, picture, path))
                   for stem, key, picture in self._film_figure_jobs()]
                + ([('derived_series', lambda path, xy=derived_series: save_result_figure(
                    xy, path, title='Derived values along the study'))] if derived_series else [])
                + [(stem, lambda path, quantity=quantity, sweep_series=sweep_series: self.sweep_figure(
                    quantity, path, series=sweep_series))
                   for stem, quantity, sweep_series in self._sweep_figure_jobs(series)]
                + [(f'spread_{name}', lambda path, name=name, xy=xy: save_result_figure(
                    xy, path, title=f'Spread of {name}')) for name, xy in self._spread_plots()]
                + [(f'study_{name}_vs_{parameter}', lambda path, title=f'{name} vs {parameter}', xy=xy:
                    save_result_figure(xy, path, title=title)) for name, parameter, xy in self._study_plots()]
                + [(f'derived_{plot}', lambda path, plot=plot, xy=xy: save_result_figure(xy, path, title=plot))
                   for plot, xy in derived_plots]
                + [(f"{key}_vs_{x_column or 'row'}",
                    lambda path, key=key, x_column=x_column: self._table_curve_figure(key, x_column, path))
                   for key, x_column in table_plots]
                + [(f'curve_{curve.name}', lambda path, curve=curve: self._line_curve_figure(curve, path))
                   for curve in line_curves]
                + [(stem, lambda path, stem=stem, render=render: render(stem, path))
                   for stem, render in _scene_figure_jobs(self)])

    def _field_pictures(self, key):
        """[(figure name, FieldData of the cut)] of the 3D field `key` (api.field_pictures); [(key, None)] in 2D."""
        if self.spec is None or self.spec.domain.size_z is None:
            return [(key, None)]
        cuts = shown_cuts(self, key)[0]
        return list(zip(picture_names(key, cuts), cuts)) or [(key, None)]   # _field_figure says why there is none

    def _film_figure_jobs(self):
        """[(figure stem '<physics>.film_view_<picture>', result key, picture)] of the helium films."""
        return [(f'{key}_{picture}', key, picture) for key, result in self._data.results.items()
                if result.get('kind') == 'film_view'
                for picture in film_pictures(FilmScene.from_arrays(result['scene']))]

    def _film_figure(self, key, picture, path, title=''):
        """One picture of a film_view result; its heading names the physics where a model has several films."""
        result = self._cached_result(key)
        several = sum(stored.get('kind') == 'film_view' for stored in self._data.results.values()) > 1
        return save_film_figure(FilmScene.from_arrays(result['scene']), path, picture, title,
                                subject=key.partition('.')[0] if several else '')

    def _spread_plots(self):
        """[(derived value, histogram 'xy' with its limits)] of a parameter study's random samples, [] without."""
        report = self._data.summary.get('parameter_study')
        if not report or 'sample' not in report['table']['kind']:
            return []
        units = derived_units(self.spec, self._data.summary)
        plots = [(name, histogram_xy(report, name, units.get(name, ''))) for name in report['statistics']]
        return [(name, xy) for name, xy in plots if xy is not None]

    def _study_plots(self):
        """[(derived value or curve, parameter, 'xy')] of a parameter study: a grid's values over each of its parameters,
        and those over the sweep in every run; [] of another study."""
        report = self._data.summary.get('parameter_study')
        if not report:
            return []
        units = derived_units(self.spec, self._data.summary)
        return grid_plots(report, units) + study_sweep_plots(self.spec, report, units)

    def _sweep_figure_jobs(self, series=None):
        """[(figure stem, sweep_figure quantity, its series)] of a sweep run from analytic.sweep_quantities (its
        'final' and 'table' entries have no figure): sweep_derived, sweep_<key> per result with a curve (series: the
        CLI --series where that result has it, else None), sweep_series_<name> per derived-series name; [] without a
        sweep."""
        sweep = self._data.summary.get('sweep')
        if not sweep:
            return []
        quantities = sweep_quantities(sweep, self._data.sweep_results)
        jobs = [('sweep_derived', 'derived', None)] if any(kind == 'derived' for kind, _, _ in quantities) else []
        keys = dict.fromkeys(name for kind, name, _ in quantities if kind == 'result')
        with_series = {name for kind, name, choice in quantities if kind == 'result' and series and choice == series}
        return (jobs + [(f'sweep_{key}', key, series if key in with_series else None) for key in keys]
                + [(f'sweep_series_{name}', f'{_DERIVED_SERIES_QUANTITY}{name}', None)
                   for kind, name, _ in quantities if kind == 'series'])

    def sector_result(self, physics, feature=None, combined=False):
        """Result dict of (physics, feature) or 'physics.feature' per parity sector of a parity_sectors run
        (summary()['parity_sectors']['labels'] order; None where a sector has none), live, closed or loaded alike;
        combined=True: the one stored result of the drawn source alone (core.mirror.combine_sector_result: far fields
        per angle, fluxes symmetric about every plane, membrane probes, ports and mode projections), KeyError where no
        rule combined it."""
        physics, feature = _result_key_parts(physics, feature)
        key = f'{physics}.{feature}'
        if combined:
            combined_results = self._data.sector_combined_results
            if key not in combined_results:
                raise KeyError(f"no combined sector result {key!r}; combined: "
                               f"{', '.join(sorted(combined_results)) or 'none'} (far_field, flux_spectrum on "
                               'a line / plane / box reaching every mirror plane, membrane field_probe / port / '
                               f'mode_projection, of a run where every sector ran){self._outcome_text()}')
            return copy.deepcopy(combined_results[key])
        sector_results = self._data.sector_results
        if not any(key in results for results in sector_results):
            saved = sorted({name for results in sector_results for name in results})
            raise KeyError(f"no sector result {key!r}; sector results: "
                           f"{', '.join(saved) or 'none (no parity sectors)'}{self._outcome_text()}")
        return [copy.deepcopy(results[key]) if key in results else None for results in sector_results]

    def derived_curves(self) -> list:
        """[(plot, 'xy' result or None, {curve name: error text})] of the spec's derived curves
        (analytic.derived_curve_plots) over the final feature results and the last build's parameters; those with
        'sweep:<name>' inputs over the finished parameter sweep."""
        if self.spec is None or not self.spec.derived_curves:
            return []
        return curve_plots(self.spec, self._data.summary.get('sweep'), self._cached_result, self._built_parameters())

    def figure(self, what, path, title='', freq_index=None, series=None, vectors=None) -> str:
        """PNG (viz.result_plots) of a field ('physics.component' or a unique component; fields win; in 3D its
        first cut, another one by the name figures=True gives it, 'physics.component_x_2.5um') or a feature result
        'physics.feature' (freq_index: DFT frequency, default the brightest; series: only that series of an xy
        result). A helium film's result 'physics.film_view' has several pictures (viz.film_figure.film_pictures):
        'physics.film_view_thickness' (the plain name too), '.._flow', '.._wave_<number>', '.._time'. The format
        follows the path's suffix (.png, .svg, .pdf); returns the path. vectors (2D Cartesian field figures):
        'streamlines' or 'arrows' of the field's in-plane vector over the map (the components of its own base,
        '<base>_x' / '_y', or of the vector the web page's flow follows: api.pages.flow_plan; heat: -grad T scaled to
        the heat flux), on the same state; ValueError when the field has none. Sweep overlays: sweep_figure."""
        matches = self._field_matches(what, None)
        if len(matches) > 1:
            raise self._field_lookup_error(what, None, matches)
        if matches:
            if freq_index is not None or series is not None:
                raise ValueError(f'freq_index and series apply to feature results, not to the field {matches[0]!r}')
            return self._field_figure(matches[0], path, title, vectors)
        if vectors is not None:
            raise ValueError(f'vectors applies to field figures, not to the result {what!r}')
        if what in self.result_names():
            return self._result_figure(what, path, title, freq_index, series)
        for key in self.field_names() if vectors is None else ():
            if what.startswith(f'{key}_'):
                cut = dict(self._field_pictures(key)).get(what)
                if cut is not None:
                    return self._field_figure(key, path, title, cut=cut)
        film, found, picture = what.partition('.film_view_')
        if found and f'{film}.film_view' in self.result_names():
            if freq_index is not None or series is not None:
                raise ValueError(f'freq_index and series do not apply to the film picture {what!r}')
            return self._film_figure(f'{film}.film_view', picture, path, title)
        raise KeyError(f"no field or feature result {what!r}{self._left_out_text(what)}{self._outcome_text()}; "
                       f"fields: {', '.join(self.field_names()) or 'none'}; "
                       f"results: {', '.join(self.result_names()) or 'none'}")

    def scene_figure(self, path, field=None, physics=None, planes=None, z_stretch=1.0, view=None) -> str:
        """3D models: api.scene_figure of the run's model (built parameters) with field (name as in field(); None =
        objects only) on cut planes in one colour scale: live, planes [(axis, position [m])] (default the stored cuts
        and, on the other axes, a cut through the structure); closed / loaded, the planes of its figures
        (api.field_pictures) and a saved z cut that holds the field."""
        if self.spec is None:
            raise ValueError('scene_figure needs the model spec of the run (missing from this run directory)')
        if self.spec.domain.size_z is None:
            raise ValueError('scene_figure needs a 3D model (domain size_z set)')
        field_planes = [] if field is None else self._scene_planes(field, physics, planes)
        return _save_scene_figure(self.spec, self._built_parameters(), path, field_planes=field_planes,
                                  z_stretch=z_stretch, view=view)

    def _default_cut_planes(self, name=None, physics=None):
        """Live 3D default cuts, per axis: the window cell at a mirror plane of the field's physics (core.mirror
        mirror_faces, Cartesian domains; the lo face when both), else the cell centre nearest the middle of the
        material objects not spanning the window along it (scene_3d.object_cut_targets), else the window middle."""
        targets, mirrored_hi = {}, {}
        if self.spec is not None:
            if self._cut_targets is None:
                self._cut_targets = object_cut_targets(build_scene(self.spec, self._built_parameters(), get_registry()))
            targets = self._cut_targets
            matches = self._field_matches(name, physics) if name is not None else []
            if len(matches) == 1 and self.spec.domain.coordinates == 'cartesian':
                for face in mirror_faces(self._state_spec(), matches[0].partition('.')[0]):
                    if face.endswith('_lo') or face[0] not in mirrored_hi:
                        mirrored_hi[face[0]] = face.endswith('_hi')
        planes = []
        for axis in ('x', 'y', 'z'):
            centres = list(self.session.cut_centers(axis))
            if not centres:
                continue
            if axis in mirrored_hi:
                position = centres[-1] if mirrored_hi[axis] else centres[0]
            elif axis in targets:
                position = min(centres, key=lambda centre: abs(centre - targets[axis]))
            else:
                position = centres[len(centres) // 2]
            planes.append((axis, position))
        return planes

    def _stored_picture(self, keys, field_data):
        """The finer picture (study cut_samples) a snapshot holds of field_data, the saved state's field of keys[0]:
        its values are the same; field_data itself without one."""
        for snapshot in reversed(self._stored_snapshots()):
            stored = snapshot.fields.get(keys[0])
            if (stored is not None and finer_picture(stored) and stored.plane == field_data.plane
                    and np.array_equal(stored.values, field_data.values, equal_nan=True)):
                return display_data(stored)
        return field_data

    def _scene_planes(self, name, physics, planes):
        """FieldData cuts of scene_figure (see there); ValueError when none is available."""
        if self.is_live:
            if planes is None:
                planes = self._shown_planes(self._field_matches(name, physics)[0])
            return [display_data(self.session.with_picture(self.field(name, physics, plane=tuple(plane))))
                    for plane in planes]
        if planes is not None:
            raise ValueError('planes= needs live Results (saved fields are the mid-height z cut; the study '
                             'stored_cuts planes come with the snapshots)')
        saved = self.field(name, physics)
        key = f'{saved.physics}.{saved.component}'
        cuts = [cut for cut in shown_cuts(self, key)[0] if cut.plane is not None]
        if all(cut.plane[0] != 'z' for cut in cuts) and saved.plane is not None and holds_values(saved):
            cuts.insert(0, self._stored_picture([key], saved))
        if not cuts:
            raise ValueError(f'no saved cut plane of field {name!r} (an older run directory without plane records)')
        return cuts

    def _shown_planes(self, key):
        """Live cuts of the 3D field `key` in a scene or page: the planes of its figures (api.field_pictures) and, on
        every other axis, the cut through the structure."""
        planes = [(plane[0], float(plane[1])) for entry in picture_entries(self, key) if not entry['outside']
                  for plane in [entry['plane']]]
        axes = {axis for axis, _ in planes}
        return sorted([*planes, *(plane for plane in self._default_cut_planes(key) if plane[0] not in axes)])

    def save_light(self, path, physics=None, n_resonances=0) -> Path:
        """Write the first n_resonances (0: all) solved resonances of an em_fdfd_3d physics on tetrahedra (physics: its
        name, None: the only one) into the file `path` (.light.npz) for the optomechanical_coupling of another model
        (light_source file); live Results of an eigenfrequency or optomechanics study only. Returns the path. The
        saved_light feature writes the same file with the results of every run."""
        from ..physics.em3d.saved_light import EXTENSION, model_record, write_light
        if not self.is_live:
            raise ValueError('save_light needs live Results: a results directory keeps pictures of the field, not its '
                             'coefficients. Call it before close(), or add a saved_light feature to the light physics '
                             'and take its file from the results directory')
        solvers = self.session.physics
        names = [name for name, solver in solvers.items() if getattr(solver, 'fem', None) is not None
                 and getattr(solver, 'type_label', '') == 'em_fdfd_3d'] if physics is None else [physics]
        if len(names) != 1 or names[0] not in solvers:
            raise ValueError('save_light: name the em_fdfd_3d physics on tetrahedra (physics=): of '
                             f"{', '.join(solvers)} "
                             + (f"{', '.join(names)} can be saved" if physics is None and names else
                                'none can be saved' if physics is None else f'none is {physics!r}'))
        self._check_solved(names[0])
        path = Path(path)
        if not path.name.endswith('.npz'):
            path = path.with_name(path.name + EXTENSION)
        data, _ = write_light(solvers[names[0]], n_resonances, model_record(self.session.spec, names[0]),
                              self.session.parameters)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def mode_fields(self, mode=1, physics=None):
        """The complex fields of one solved mode of an em_modes physics (physics: its name, None: the only one; mode: its
        number in the mode table), at points with integration weights, for overlap integrals:
            a, b = results.mode_fields(1), results.mode_fields(2)
            overlap = 0.5 * np.sum(a.weights * (a.ex * np.conj(b.hy) - a.ey * np.conj(b.hx)))   # [W]
        Arrays (n,): x, y [m], weights [m^2], ex .. ez [V/m], hx .. hz [A/m] (complex128 phasors of exp(j (omega t -
        beta z)) of a mode that carries 1 W), eps_xx, eps_yy, eps_zz, cells; also e and h (3, n), beta, n_eff, wavelength
        (physics.em.mode_fields.ModeFields). The points are the cell centres of the window on a grid and quadrature
        points on triangles, the same for every mode; weights count the mirror images. field('modes.ex') and its
        pictures hold the real part only. Live Results only (not after close(), nor loaded from a directory); after a
        study over wavelengths: the last one."""
        if not self.is_live:
            raise ValueError('mode_fields needs live Results: a results directory keeps pictures of the mode, not its '
                             'complex field. Call it before close(), on the Results that api.run returned (a sweep: run '
                             'the value of interest alone)')
        return self.session.mode_fields(mode, physics)

    def _tell_real_part(self, key, values, stored):
        """RuntimeWarning when the field just read is the real part of a mode component and negligible beside it
        (mode_fields.real_part_note); stored: the {key: field} it lies in, whose |E| / |H| takes the place of the
        component's modulus, None: the live mode."""
        name, _, component = key.partition('.')
        if self.spec is None or component not in ('ex', 'ey', 'ez', 'hx', 'hy', 'hz') or all(
                physics.name != name or physics.type != 'em_modes' for physics in self.spec.physics):
            return
        from ..physics.em.mode_fields import real_part_note
        if stored is None:
            note = real_part_note(component, *self.session.physics[name].component_shares().get(component, (1.0, 1.0)))
        else:
            modulus = stored.get(f'{name}.{component[0]}_abs')
            if modulus is None:
                return
            peaks = [float(np.nanmax(np.abs(array), initial=0.0)) for array in (values, modulus.values)]
            note = real_part_note(component, *peaks, text=f' of |{component[0].upper()}|')
        if note:
            warnings.warn(note, RuntimeWarning, stacklevel=3)

    def save(self, path, save_arrays=True) -> Path:
        """Write summary.json, log.txt, model.json and (save_arrays) results.npz into the directory path, copying the
        figures/*.png of out_dir (missing ones are unlisted); a live Results first stacks every DFT frequency into
        'intensity_all'. Returns the directory."""
        return self._save(Path(path), save_arrays, {})

    def _save(self, directory, save_arrays, written_files):
        """save() body; written_files (dict) receives 'arrays' / 'model' -> file name as save_results writes them."""
        if save_arrays and self.is_live:
            for key in self._unstacked_dft_keys():
                self._stack_dft(key)
        self._data.log_lines = list(self.log)
        data = self._data
        if self.out_dir is not None and directory.resolve() != Path(self.out_dir).resolve():
            # a summary copy: save_results sets its 'files', which must keep describing out_dir
            data = replace(data, figure_files=self._copy_figures(directory), page_files=[], summary=dict(data.summary))
        save_results(directory, data, save_arrays=save_arrays, written_files=written_files)
        return directory

    def close(self, copy_to_host=True):
        """Copy the stored fields and feature results (DFT: every frequency) to host memory unless copy_to_host is
        False, then close the GPU session (leak check) and, on Linux, return the freed RAM to the system; afterwards
        CPU-only. Idempotent."""
        self._close(copy_to_host)

    # ---- internal ----
    def _close(self, copy_to_host):
        if self.session is None:
            return
        problems = self._copy_to_host() if copy_to_host else []
        lines = [_log_line(self._log_start, 'warning', f'before closing: {text}') for text in problems]
        lines += self._release()
        host_memory.return_freed_memory()
        if lines:
            self.log.extend(lines)
            self._append_to_log_file(lines)

    def _copy_to_host(self):
        """Cache every stored field and built feature result still missing, then stack the DFT intensities; returns
        the failures as text (the session is closed regardless)."""
        session, data = self.session, self._data
        problems = []
        for key in data.summary.get('stored_fields') or []:
            if key in data.fields:
                continue
            physics, _, component = key.partition('.')
            try:
                data.fields[key] = _host_field_record(session, physics, component)
            except Exception as exc:   # recorded as text only (rule: no exception kept across the release)
                problems.append(f'field {key}: {_error_text(exc)}')
        for key in self.result_names():
            if key in data.results:
                continue
            physics, _, feature = key.partition('.')
            try:
                data.results[key] = session.feature_result(physics, feature)
            except ResultNotSolved as exc:   # nothing is lost: this study gives no such result
                self._left_out[key] = str(exc)
            except Exception as exc:
                problems.append(f'result {key}: {_error_text(exc)}')
        for key in self._unstacked_dft_keys():
            try:
                self._stack_dft(key)
            except Exception as exc:
                problems.append(f'DFT intensities of {key}: {_error_text(exc)}')
        return problems

    def _release(self):
        """study.release_session on the session -> its log lines (leak warnings). The leak check runs only when no
        live api Results was built later (sessions built earlier sit inside this one's baseline)."""
        session, self.session = self.session, None
        _LIVE_RESULTS.discard(self)
        built_later = any(other.build_sequence > self.build_sequence for other in list(_LIVE_RESULTS))
        lines = []

        def keep_log_line(event):
            if isinstance(event, LogEvent):
                lines.append(_log_line(self._log_start, event.level, event.message))

        release_session(None, session, emit=None if built_later else keep_log_line)
        return lines

    def _copy_figures(self, directory):
        """Copy the listed figures from out_dir into directory; returns the relative paths that existed and were
        copied."""
        copied = []
        for relative in self._data.figure_files:
            source = Path(self.out_dir) / relative
            if not source.is_file():
                continue
            target = directory / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            copied.append(relative)
        return copied

    def _append_to_log_file(self, lines):
        """Append close-time lines to <out_dir>/log.txt (a failure is noted in self.log only)."""
        if self.out_dir is None:
            return
        log_path = self.out_dir / 'log.txt'
        try:
            with open(log_path, 'a', encoding='utf-8', newline='\n') as handle:   # LF, as results_io.save_results
                handle.write(''.join(f'{line}\n' for line in lines))
        except OSError as exc:
            self.log.append(_log_line(self._log_start, 'warning', f'cannot append to {log_path}: {exc}'))

    def _field_matches(self, name, physics, names=None):
        """Entries of names (default field_names()) matching 'physics.component' or a bare component (and physics
        when given)."""
        names = self.field_names() if names is None else names
        if '.' in name:
            matches = [name] if name in names else []
        else:
            matches = [key for key in names if key.partition('.')[2] == name]
        return [key for key in matches if physics is None or key.partition('.')[0] == physics]

    def _field_lookup_error(self, name, physics, matches, names=None):
        names = self.field_names() if names is None else names
        owner = '' if physics is None else f' of physics {physics!r}'
        problem = f'is ambiguous ({", ".join(matches)})' if matches else 'is not available'
        reason = '' if matches else self._unlisted_reason(name, physics)
        outcome = '' if matches else self._outcome_text()
        return KeyError(f"field {name!r}{owner} {problem}{reason}{outcome}; fields: {', '.join(names) or 'none'}")

    def _outcome_text(self) -> str:
        """'; the run failed: <its first error> (<where the rest is>)' for the errors of every reader, '; the run ended
        <status>: ..' after a time-out, a stop or failed sweep values; '' of a completed run."""
        message = ' '.join(str(self._data.summary.get('message') or '').split())
        if self.status not in ('failed', 'partial', 'timeout', 'cancelled') or not message:
            return ''
        if len(message) > _OUTCOME_TEXT_LENGTH:
            message = message[:_OUTCOME_TEXT_LENGTH].rstrip() + ' ...'
        log = '.log' if self.out_dir is None else str(Path(self.out_dir) / 'log.txt')
        if self.status == 'failed':
            return f"; the run failed: {message} (more in summary()['errors'] and {log})"
        return f'; the run ended {self.status}: {message} (more in {log})'

    def _left_out_text(self, key) -> str:
        """' (<why>)' of a result the run built but could not give, '' of any other key; a loaded run: from its summary
        and log."""
        other_study = (self._data.summary.get('results_not_applicable') or {}).get(key)
        if other_study is not None:
            effect = other_study.get('effect')   # not in summaries of older runs
            return (f" (not applicable in this study: filled by {', '.join(other_study['filled_by'])}"
                    + (f'. {effect}' if effect else '') + ')')
        reason = self._left_out.get(key) or (self._data.summary.get('results') or {}).get(key, {}).get('error')
        if reason is None:
            told = not_solved_text(key, '').rstrip(')')
            reason = next((line[line.index(told):] for line in self.log if told in line), None)
        return '' if reason is None else f' ({reason})'

    def _study_failed(self) -> bool:
        """True when the study itself raised; False for a run that failed after it (balances, the report)."""
        return self.status == 'failed' and (not self.session.run_finished if self.is_live
                                            else self._data.summary.get('parameters', '') is None)

    def _unsolved_text(self, physics) -> str:
        """Why the live state of a physics is no solution: the study did not get to its end, no solve or time step of
        it has returned, and its primary field is one number (what a solver starts from) or NaN; else ''."""
        session = self.session
        if (not self.is_live or physics not in session.physics
                or not (self.status in ('timeout', 'cancelled') or self._study_failed())
                or session.runner.tick > 0 or physics in session.runner.solved):
            return ''
        primary = primary_field_info(session.renderer(physics).field_infos.values())
        if primary is None:
            return ''
        try:
            values = session.field(primary.name, physics=physics).values
        except Exception:   # nothing known: the caller's own read tells what is wrong
            return ''
        values = values[np.isfinite(values)]
        if values.size and values.min() != values.max():   # the last iterate of a failed solve is worth a look
            return ''
        held = f'{values[0]:.6g}' if values.size else 'NaN'
        return f'physics {physics!r} was not solved ({primary.name} is {held} everywhere)'

    def _check_solved(self, physics):
        """Before a field or result of a physics is read: ResultNotSolved when the run ended before it was solved
        (_unsolved_text); one RuntimeWarning per Results that a failed study left no finished solution."""
        reason = self._unsolved_text(physics)
        if reason:
            raise ResultNotSolved(reason + self._outcome_text())
        if self._study_failed() and not self._told_unfinished and (self.is_live or self._data.fields
                                                                   or self._data.results):
            self._told_unfinished = True
            warnings.warn('fields and results are the state a failed study left, no finished solution'
                          f'{self._outcome_text()}', RuntimeWarning, stacklevel=3)

    def _unlisted_reason(self, name, physics) -> str:
        """' (<why>)' when the live session's renderer refuses that unlisted field with a reason (its field_info raises
        ValueError, e.g. a solid's om_integrand without an evaluated optomechanical_coupling), else ''."""
        field_physics, _, component = name.partition('.') if '.' in name else (physics, '', name)
        if not self.is_live or field_physics is None or field_physics not in self.session.physics:
            return ''
        try:
            self.session.renderer(field_physics).field_info(component)
        except ValueError as exc:
            return f' ({exc})'
        except KeyError:
            return ''
        return ''

    def _stored_snapshots(self):
        """Host Snapshots: the cache filled after the run (also closed / loaded), else the live session's list."""
        if not self._data.snapshots and self.is_live:
            return self.session.snapshots
        return self._data.snapshots

    def _field_figure(self, key, path, title='', vectors=None, cut=None):
        """Field PNG from the host cache (else fetched live), in 3D of cut (default the first of _field_pictures);
        default title the field label, time label and cut plane; ValueError without a finite value to draw; vectors:
        'streamlines' / 'arrows' of the field's in-plane vector (figure)."""
        def field_data(field_key):
            record = self._data.fields.get(field_key)
            if record is None:
                physics, _, component = field_key.partition('.')
                self._check_solved(physics)
                record = _host_field_record(self.session, physics, component)
            return record.field_data()

        several_meshes = self.spec is not None and len(self.spec.used_meshes()) > 1   # S7.2: name the field's mesh
        if cut is None and self.spec is not None and self.spec.domain.size_z is not None:
            self._check_solved(key.partition('.')[0])
            cuts, beside = shown_cuts(self, key)
            if not cuts:
                raise ValueError(f"no saved cut plane holds a value of {key!r}"
                                 + (f" ({', '.join(plane_text(plane) for plane in beside)})" if beside else '')
                                 + ': give the study stored_cuts through the objects that hold it, and run again')
            cut = cuts[0]
        shown = self._stored_picture([key], field_data(key) if cut is None else cut)
        if not np.any(np.isfinite(shown.values)):
            where = '' if shown.plane is None else f' on the cut {plane_text(shown.plane)}'
            raise ValueError(f'{key!r} has no finite value{where}: nothing to draw')
        if vectors is None:
            return save_field_figure(shown, path, title=title, show_mesh=several_meshes)
        if vectors not in VECTOR_STYLES:
            raise ValueError(f'vectors must be one of {VECTOR_STYLES} or None, got {vectors!r}')
        if field_line(shown) is not None:
            raise ValueError(f'field {key!r} lies on one row of cells and is drawn as a curve: no {vectors} over it')
        plan = flow_plan(self.spec, key, set(self.field_names()), any_type=True)
        if plan is None:
            raise ValueError(f'field {key!r} has no in-plane vector to draw as {vectors} (2D Cartesian models only: '
                             "components '<base>_x' / '<base>_y' of its base or of its physics' flow vector)")
        flow, _infos = flow_label(plan, field_data)
        arrows = flow_vectors(plan, field_data)
        if np.shape(arrows.x) != np.shape(shown.values) and plan[0] == 'pair':
            raise ValueError(f'{plan[1]} lies on other samples than {key!r}: no vector overlay')
        return save_field_figure(shown, path, title=title, show_mesh=several_meshes, vectors=arrows,
                                 vector_style=vectors, vector_label=flow.label)

    def _built_parameters(self):
        """Parameters of the session the results come from (summary 'parameters'; an older summary: from the spec)."""
        return built_parameters(self.spec, self._data.summary)

    def _cached_result(self, key):
        """Host-cached result dict of 'physics.feature', else result(key) (fetched live; KeyError when not saved)."""
        result = self._data.results.get(key)
        return result if result is not None else self.result(key)

    def _result_figure(self, key, path, title='', freq_index=None, series=None):
        """Feature-result PNG from the host cache (else fetched live); a live DFT result without stacked intensities
        is fetched at one frequency (the given one, else the brightest); series keeps one series of an xy result."""
        physics, _, feature = key.partition('.')
        result = self._data.results.get(key)
        if result is None:
            result = self.result(key)
        kind = result.get('kind')
        if kind == 'film_view' and freq_index is None and series is None:
            return self._film_figure(key, 'thickness', path, title)
        if freq_index is not None and kind != 'dft_fields':
            raise ValueError(f'freq_index applies to dft_fields results; {key!r} is a {kind} result')
        if series is not None:
            if kind != 'xy' or series not in result['series']:
                available = ', '.join(result['series']) if kind == 'xy' else f'none (a {kind} result)'
                raise ValueError(f'{key!r} has no xy series {series!r}; series: {available}')
            result = {**result, 'series': {series: result['series'][series]},
                      'series_units': {series: (result.get('series_units') or {}).get(series, '')}}
        if self.is_live and kind == 'dft_fields' and 'intensity_all' not in result:
            if freq_index is None:
                freq_index = self._brightest_frequency(key, physics, feature, len(result['frequency']))
            result = self.session.feature_result(physics, feature, freq_index=freq_index)
            freq_index = None   # the result now holds the 2D 'intensity' of that frequency
        return save_result_figure(result, path, title=title or self._titled(key), freq_index=freq_index,
                                  curves=self._analytic_overlays(key, result))

    def _titled(self, key) -> str:
        """'label of the feature (key)', the key alone where the model does not tell it."""
        physics, _, name = key.partition('.')
        for physics_spec in () if self.spec is None else self.spec.physics:
            for feature in physics_spec.features if physics_spec.name == physics else ():
                if feature.name == name:
                    return f'{get_registry().physics_type(physics_spec.type).feature_type(feature.type).label} ({key})'
        return key

    def _analytic_overlays(self, key, result):
        """[(name, abscissa, values, series)] of the analytic curves targeting result key (far field: per curve one at
        each drawn wavelength, labelled with it; ratio-plot and FFT curves have no figure, table curves their own, flux
        spectra only series '' / 'power': the figure's one panel), over the last build's parameters."""
        kind = result.get('kind')
        curves = [] if self.spec is None else [curve for curve in self.spec.analytic_curves
                                               if curve.target == key and curve.series not in (RATIO_SERIES, FFT_SERIES)
                                               and (kind != 'flux_spectrum' or curve.series in _FLUX_FIGURE_SERIES)]
        if not curves or kind not in CURVE_RESULT_KINDS or kind == 'table':
            return []
        parameters = self._built_parameters()
        curves = self._available_curves(curves, parameters)
        if kind == 'far_field':   # save_result_figure colours curve k like far_field_wavelengths(result)[k % n]
            drawn = [float(wavelength) for wavelength in far_field_wavelengths(result)]
            return [(curve.name if len(drawn) == 1 else f'{curve.name}, {wavelength_label(wavelength)}',
                     *feature_curve(curve, result, parameters, wavelength=wavelength), curve.series)
                    for curve in curves for wavelength in drawn]
        return [(curve.name, *feature_curve(curve, result, parameters), curve.series) for curve in curves]

    def _available_curves(self, curves, parameters) -> list:
        """The analytic curves without those of a parameter that has no value here (the run has warned of them)."""
        return [curve for curve in curves if not missing_parameters(curve, self.spec, parameters)]

    def _table_curve_figure(self, key, x_column, path):
        """PNG of a table result's numeric columns vs x_column ('' = row) with its curves of that x_column dashed."""
        result = self._data.results[key]
        parameters = self._built_parameters()
        curves = [(curve.name, *feature_curve(curve, result, parameters), curve.series)
                  for curve in self._available_curves(self.spec.analytic_curves, parameters)
                  if curve.target == key and curve.x_column == x_column]
        return save_result_figure(table_xy(result, x_column), path, title=f"{self._titled(key)} vs {x_column or 'row'}",
                                  curves=curves)

    def _line_curve_figure(self, curve, path):
        """PNG of the field profile along an analytic curve's line (final state, its plane or its snapshot) with the
        curve dashed."""
        parameters = self._built_parameters()
        profile = self._line_profile(curve, parameters)
        curves = [(curve.name, *line_curve(curve.expression, parameters, profile.start, profile.end, z=profile.height))
                  for curve in self._available_curves([curve], parameters)]
        return save_line_profile_figure(profile.distance, profile.samples, profile.info.label, profile.info.shown_unit,
                                        path, title=profile.title, curves=curves)

    def _line_profile(self, curve, parameters):
        """_CurveProfile of the field along a line curve: final state (its plane) or its snapshot; the figure and
        curve_error share it. 3D segments, and every line on triangles and tetrahedra, read the solution
        (_solution_profile), other lines the cells of the field. Where an element mesh's run holds no such profile the
        stored picture is read, as note and title say."""
        start, end = line_endpoints(curve.line, parameters)
        title = f'{curve.field} along {curve.name}'
        if curve.snapshot is not None:
            stored = self._stored_snapshots()
            index = snapshot_index(curve.snapshot, [snapshot.label for snapshot in stored])
            title += f" ({stored[index].label or f't = {stored[index].time:.6g} s'})"
        side = ''
        if curve.interface:
            side = f' ({curve.interface} side)' + (f', {curve.projection} part' if curve.projection else '')
        profile = self._solution_profile(curve, start, end, line_plane(curve, parameters),
                                         None if curve.snapshot is None else index)
        if profile is not None:
            height = profile.start[2] if len(profile.start) > len(start) else None
            return _CurveProfile(start, end, profile.distance, profile.values, profile.centres[:len(start)],
                                 profile.info, height, title + side)
        if is_segment_3d(curve.line) or (curve.plane is not None and curve.snapshot is not None):
            where = 'the final state' if curve.snapshot is None else f'snapshot {index}'
            raise ValueError(f"{where} holds no profile of line curve '{curve.name}' (snapshots store the 3D segments, "
                             'and on element meshes every line, of the line curves of the model they ran; an older run '
                             'may hold none)')
        keys = line_curve_field_keys(curve)   # projected: the y component too
        if curve.snapshot is None:
            # polar / spherical interface curves read the (r, angle) cells themselves (older saves: the image)
            native = (bool(curve.interface) and self.spec.domain.coordinates != 'cartesian'
                      and (self.is_live or all(key in self._data.fields and self._data.fields[key].keeps_cells
                                               for key in keys)))
            plane = line_plane(curve, parameters)
            fields = [self.field(key, plane=plane, native=native) for key in keys]
        else:
            kept = stored[index].fields
            native = bool(curve.interface) and all(key in kept and kept[key].keeps_cells for key in keys)
            fields = [self.snapshot_field(index, key, native=native) for key in keys]
        fields = [analysis_data(field_data, f"line curve '{curve.name}'") for field_data in fields]
        field_data, info = fields[0], fields[0].info
        if curve.interface:   # one-sided samples at the line points themselves (igor 1.8)
            distance, samples, (centre_x, centre_y) = interface_line_profile(
                self.spec, parameters, curve.interface, field_data, start, end,
                partner_data=fields[-1] if curve.projection else None, projection=curve.projection)
            if curve.projection:
                info = projected_info(info, curve.projection)
        else:
            distance, samples, centre_x, centre_y = line_profile(field_data.values, field_data.extent, start, end,
                                                                 field_data.x_centers, field_data.y_centers)
        note = PICTURE_READ if field_on_elements(self.spec, split_key(curve.field, 'physics.component')[0]) else ''
        return _CurveProfile(start, end, distance, samples, (centre_x, centre_y), info, field_plane_height(field_data),
                             title + side + (' (read from the picture)' if note else ''), note)

    def _solution_profile(self, curve, start, end, plane, index):
        """LineProfile of a line curve from the solution: of the live state, else the one stored with snapshot `index`
        (None: the snapshot of the saved state); None where there is none (a tensor mesh: the field holds the cells; a
        run saved before profiles were stored)."""
        physics, component = split_key(curve.field, 'physics.component')
        side, final = (curve.interface, curve.projection), index is None
        if index is None:
            self._check_solved(physics)
            if self.is_live and len(start) == 3:
                return self.session.segment_profile(component, start, end, physics=physics, sampling=curve.sampling)
            if self.is_live:
                return self.session.cut_line_profile(component, start, end, physics=physics, plane=plane, side=side,
                                                     spec=self.spec)
        stored = self._stored_snapshots()
        if not stored:
            return None
        if index is None:
            live = live_snapshot_index(stored)
            index = len(stored) - 1 if live is None else live
        return stored_line_profile(stored[index], curve.name, curve.field, start, end, side=side, drawn_half=final)

    def _brightest_frequency(self, key, physics, feature, n_frequencies):
        """Index of the largest max DFT intensity of the monitor quantity (from the summary digest, else fetched per
        frequency); 0 if none is finite."""
        maxima = (self._data.summary.get('results') or {}).get(key, {}).get('intensity_max')
        if not isinstance(maxima, list) or len(maxima) != n_frequencies:
            maxima = _dft_max_intensity(self.session, physics, feature, n_frequencies)
        values = np.array([math.nan if value is None else float(value) for value in maxima], dtype=np.float64)
        finite = np.isfinite(values)
        return int(np.argmax(np.where(finite, values, -np.inf))) if finite.any() else 0

    def _unstacked_dft_keys(self):
        return [key for key, result in self._data.results.items()
                if result.get('kind') == 'dft_fields' and 'intensity_all' not in result]

    def _stack_dft(self, key):
        """Host float64 (n_f, mx, my) DFT intensity of the monitor quantity at every frequency into the cached
        result's 'intensity_all'."""
        result = self._data.results[key]
        physics, _, feature = key.partition('.')
        result['intensity_all'] = _dft_intensity_stack(self.session, physics, feature, result)


def _result_key_parts(physics, feature):
    """(physics, feature) of result(physics, feature) or result('physics.feature')."""
    if feature is not None:
        return physics, feature
    physics_name, dot, feature_name = str(physics).partition('.')
    if not dot or not physics_name or not feature_name:
        raise KeyError(f"result key {physics!r} is not 'physics.feature'; pass (physics, feature) or such a key")
    return physics_name, feature_name
