"""Patch evaluation of the point probes of the FEM solids: per output group the elements whose averages the probed
nodal values need, and one interpolation row per probe over their local dof values. The displayed strain / stress /
energy at a dof is the mean over the elements sharing it (fem.assembly.nodal_average, nodal_average_3d), so a probe
needs the elements of its own dofs only; FEMSolidCommon._record_probes decides when (_probe_patch_covers).
BufferedProbe: the FieldProbe of these solids. Numpy."""
import numpy as np

from ...core.monitors import FieldProbe


class BufferedProbe(FieldProbe):
    """FieldProbe of a solid that may hold its last samples as device rows: get_data calls flush() first
    (structural_dynamics.DynamicSolid._flush_probe_rows; nothing without rows)."""

    def __init__(self, flush, *cell):
        super().__init__(*cell)
        self._flush = flush

    def get_data(self):
        self._flush()
        return super().get_data()


class ProbePatch:
    """The probes of one output group: elements (sorted mesh indices whose local dof values enter), positions (their
    indices in the solver's probe list), dofs (scalar dofs of the solid's map read by the elements) and, per probe, the
    flat (element row, local dof) entries with their weights basis_k(probe) / (elements sharing dof k). dof_map: the
    patch's own small DofMap (triangles; tetrahedra read the full map)."""

    __slots__ = ('elements', 'positions', 'dofs', 'dof_map', '_rows')

    def __init__(self, elements, positions, dofs, rows, dof_map=None):
        self.elements, self.positions, self.dofs, self.dof_map = elements, positions, dofs, dof_map
        self._rows = rows   # [(component, flat entries int64, weights float64)] in the order of positions

    def values(self, outputs) -> list:
        """One float per probe from {component: (p, n_local) values at the local dof points of `elements`}; 0 for a
        component the outputs do not hold and for a probe no averaging element touches (as the whole-mesh nodal
        arrays)."""
        found = []
        for component, entries, weights in self._rows:
            local = outputs.get(component)
            found.append(0.0 if local is None or not entries.size
                         else float(np.ascontiguousarray(local).reshape(-1)[entries] @ weights))
        return found


def probe_patch(targets, element_dofs, elements, n_dofs) -> ProbePatch:
    """ProbePatch of targets [(position, component, dofs (k,), basis (k,))]: the value of a probe is sum_k basis_k x the
    nodal average at dofs[k] over the averaging elements `elements` (sorted mesh indices) with scalar dofs element_dofs
    (m, n_local) in a map of n_dofs dofs. One pass over the mesh, at the build only."""
    touched = np.zeros(int(n_dofs), dtype=bool)
    for _, _, dofs, _ in targets:
        touched[dofs] = True
    members = np.flatnonzero(touched[element_dofs].any(axis=1))
    patch_dofs = element_dofs[members]                                    # (p, n_local)
    flat_dofs = patch_dofs.reshape(-1)
    rows = []
    for _, component, dofs, basis in targets:
        entries, weights = [], []
        for dof, value in zip(dofs, basis):
            shared = np.flatnonzero(flat_dofs == dof)                      # one local dof per sharing element
            if shared.size:
                entries.append(shared)
                weights.append(np.full(shared.size, float(value) / shared.size))
        rows.append((component, np.concatenate(entries) if entries else np.zeros(0, dtype=np.int64),
                     np.concatenate(weights) if weights else np.zeros(0)))
    return ProbePatch(np.asarray(elements, dtype=np.int64)[members], tuple(target[0] for target in targets),
                      np.unique(flat_dofs), rows)
