"""The stored fields that a study of several runs keeps of each of them (SweepSpec.keep_fields,
ParameterStudySpec.keep_fields): which runs of a parameter study, within which size, and the host memory they take
(counted from the meshes for the memory estimate)."""
import math
from dataclasses import replace

import numpy as np

from ..core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..core.memory_estimate import FLOAT32_BYTES
from .definition_helpers import SNAPSHOT_BYTE_LIMIT, SNAPSHOT_PIXELS, TRIANGLE_FIELD_PIXELS, element_order
from .field_data import layer_axis
from .schema import known_physics

KEPT_RUNS = 40   # runs of a parameter study whose fields are kept; of more, this many evenly chosen ones
KEPT_ITEM = 'fields kept of {} (float32; as much in results.npz)'   # memory item, '5 runs' / '5 sweep values'


def kept_run_indices(count, at_most=KEPT_RUNS) -> list:
    """Runs (0-based) of a parameter study of `count` runs whose fields are kept: every one, or at_most evenly chosen
    ones with the first (the nominal run, where there is one) and the last."""
    return np.unique(np.round(np.linspace(0, count - 1, min(count, at_most))).astype(int)).tolist()


def snapshot_bytes(snapshots) -> int:
    """Host bytes the snapshots hold of their own (FieldData.stored_bytes: without the arrays a mesh shares)."""
    return sum(held.stored_bytes for snapshot in snapshots
               for fields in [snapshot.fields, *snapshot.cuts, snapshot.segments] for held in fields.values())


def mesh_array_bytes(snapshots, seen) -> int:
    """Host bytes of the display meshes (nodes, triangles, centroids, areas) of the snapshots, each array once; seen:
    {id: array} of those counted before, extended here (it holds them, so that no id is given to another array)."""
    total = 0
    for snapshot in snapshots:
        for fields in [snapshot.fields, *snapshot.cuts]:
            for held in fields.values():
                shared = [] if held.triangulation is None else list(held.triangulation[:2])
                shared += [] if held.elements is None else [held.elements.centroids, held.elements.areas]
                for array in map(np.asarray, shared):
                    if id(array) not in seen:
                        seen[id(array)] = array
                        total += array.nbytes
    return total


class KeptFields:
    """The host Snapshots kept of every run (what: 'sweep value' | 'run') within SNAPSHOT_BYTE_LIMIT in total; past it
    only the final snapshot of each is kept (one warning)."""

    def __init__(self, emit_warning, what):
        self._warn, self._what = emit_warning, what
        self._meshes, self._finals_only = {}, False
        self.stored_bytes = 0

    def take(self, snapshots) -> list:
        """List of the snapshots kept of one run (read before its session closes), without their solutions (they need
        that session's solvers)."""
        snapshots = [replace(snapshot, solutions={}) for snapshot in snapshots]
        meshes = mesh_array_bytes(snapshots, self._meshes)
        if not self._finals_only and self.stored_bytes + meshes + snapshot_bytes(snapshots) > SNAPSHOT_BYTE_LIMIT:
            self._finals_only = True
            self._warn(f'kept {self._what} snapshots exceed {SNAPSHOT_BYTE_LIMIT / 2**30:.0f} GB: from this '
                       f'{self._what} on only the final snapshot of each {self._what} is kept')
        if self._finals_only:
            snapshots = snapshots[-1:]
        self.stored_bytes += meshes + snapshot_bytes(snapshots)
        return snapshots


# ---- estimate ----
def kept_field_items(spec, parameters, registry, meshes) -> list:
    """Host (label, bytes) item of the fields a sweep or parameter study keeps of its runs, [] when it keeps none:
    per run the snapshots its study stores (time_estimate.snapshot_count) of every stored field on the meshes given
    ({name: MeshEstimate}, those of the nominal model), within the limit of KeptFields, and its display meshes once
    (each build has its own). Lines of curves are not counted."""
    study = spec.study
    varied = study.sweep if study.parameter_study is None else study.parameter_study   # of a sweep in every run: no point
    if varied is None or varied.keep_fields is not True:
        return []
    if varied is study.sweep:
        from .study import sweep_values_of   # it imports this module
        count, runs = len(sweep_values_of(spec)[1]), '{} sweep values'
    else:
        from .parameter_study import planned_runs
        count, runs = len(kept_run_indices(planned_runs(spec))), '{} runs'
    from .meshing import physics_settings   # it imports this module, as does time_estimate
    from .time_estimate import snapshot_count, study_counts
    states = max(int(snapshot_count(study_counts(spec, parameters, registry))[0]), 1)
    state = mesh_bytes = 0
    for name, mesh in meshes.items():
        orders = set()
        for physics_spec, physics_type in known_physics(spec, registry):
            if spec.mesh_of(physics_spec).name != name or mesh.kind not in physics_type.grids:
                continue
            order = element_order(physics_settings(physics_type, physics_spec, parameters))
            if fields := _stored_field_count(study, physics_type, physics_spec.name):
                state += fields * _field_bytes(spec, parameters, mesh, order)
                orders.add(order)
        mesh_bytes += sum(_display_mesh_bytes(mesh, order) for order in orders)
    if not state:
        return []
    final = state + mesh_bytes
    held = count * (states * state + mesh_bytes)
    return [(KEPT_ITEM.format(runs.format(count)), min(held, SNAPSHOT_BYTE_LIMIT + count * final))]


def _stored_field_count(study, physics_type, name) -> int:
    """Fields of the physics a snapshot stores: those of StudySpec.stored_fields, without a list all."""
    if study.stored_fields:
        return sum(str(key).partition('.')[0] == name for key in study.stored_fields)
    return sum(info.available_in(study.type) and not info.on_request for info in physics_type.output_fields)


def _plane_bytes(cells) -> int:
    """A plane of a stored field: its cells, above SNAPSHOT_PIXELS the cell samples and their display image."""
    return FLOAT32_BYTES * (cells if cells <= SNAPSHOT_PIXELS else 2 * SNAPSHOT_PIXELS)


def _display_nodes(mesh, order) -> int:
    return int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)


def _display_mesh_bytes(mesh, order) -> int:
    """Nodes (two float64) and triangles (three int32; four per element of order 2) of a triangle mesh's display,
    centroids and areas (three float64) of its elements."""
    if mesh.kind != TRIANGLE_MESH:
        return 0
    return 16 * _display_nodes(mesh, order) + (12 * (4 if order == 2 else 1) + 24) * int(mesh.n_elements)


def _field_bytes(spec, parameters, mesh, order) -> int:
    """One stored state of one field: the window (3D: the cut at mid-height and every stored cut)."""
    if mesh.kind == TRIANGLE_MESH:
        elements, (low, high) = int(mesh.n_elements), TRIANGLE_FIELD_PIXELS
        raster = min(high, max(low, 4 * elements)) if elements <= SNAPSHOT_PIXELS else 2 * SNAPSHOT_PIXELS
        return FLOAT32_BYTES * (raster + _display_nodes(mesh, order) + elements)
    normals = ['z', *(cut[0] for cut in spec.study.stored_cuts if isinstance(cut, (list, tuple)) and cut)]

    def with_layer(counts):   # study.stored_cut_planes
        layer = layer_axis(tuple(counts.values()))
        return normals if layer is None or layer in normals else [*normals, layer]

    def cut_cells(counts, normal):
        return math.prod(count for axis, count in counts.items() if axis != normal)
    if mesh.kind == TENSOR_MESH:
        counts = dict(zip('xyz', mesh.window_axis_cells))
        if mesh.domain_map is not None:   # polar, spherical, 1D: the cells themselves
            from .field_access_tensor import STORED_MAPPED_CELLS
            cells = [cut_cells(counts, normal) for normal in normals]
            return FLOAT32_BYTES * sum(count if count <= STORED_MAPPED_CELLS else 2 * SNAPSHOT_PIXELS
                                       for count in cells)
        return sum(_plane_bytes(cut_cells(counts, normal)) for normal in with_layer(counts))
    if mesh.kind != TETRAHEDRON_MESH:
        raise ValueError(f'mesh kind {mesh.kind!r}: count here what a snapshot stores on it')
    from ..fem.domain3d import SAMPLES_PER_LONGEST_SIDE, cut_sample_counts
    from .meshing import element_window_size
    sizes, finer = element_window_size(spec, parameters, mesh.kind), spec.study.cut_samples
    lattices = [SAMPLES_PER_LONGEST_SIDE]
    if isinstance(finer, int) and finer > SAMPLES_PER_LONGEST_SIDE:
        lattices.append(finer)   # the picture beside the values
    counts = [dict(zip('xyz', cut_sample_counts(sizes, samples))) for samples in lattices]
    return FLOAT32_BYTES * sum(cut_cells(lattice, normal) for lattice in counts for normal in with_layer(counts[0]))
